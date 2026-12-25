"""Named launch recipes for installed models and CLI access to configured services."""

from unicodedata import normalize

import uuid
import sys

from . import ShooError, model_settings, selection, isolation, runtime, catalog, split, bench, mcp, gpu


def _key(name):
    if (not isinstance(name, str) or not 1 <= len(name) <= 64 or not name.isprintable()
            or name != name.strip() or name.startswith('-') or '/' in name or '\\' in name):
        raise ShooError('Use a name of 1–64 visible characters without slashes or surrounding spaces.')
    return normalize('NFC', name.casefold())


def _path():
    return catalog.CONFIG.with_name('launch-presets.json')


def _read():
    data = runtime.read_json(_path(), {'schema': 1, 'presets': {}})
    if not isinstance(data, dict) or data.get('schema') != 1 or not isinstance(data.get('presets'), dict):
        raise ShooError('Invalid launch recipe file.')
    for key, row in data['presets'].items():
        if (not isinstance(row, dict) or key != _key(row.get('name'))
                or not all(isinstance(row.get(k), str) for k in ('model', 'device', 'engine', 'revision', 'stamp'))
                or not isinstance(row.get('options'), dict) or not isinstance(row.get('package'), dict)):
            raise ShooError('Invalid launch recipe entry.')
    return data['presets']


def _check_edit(rows, name, expected):
    key = _key(name)
    old = _key(expected['name']) if expected is not None else None
    if old is not None and rows.get(old) != expected:
        raise ShooError('The recipe changed. Reopen it before saving.')
    if key != old and key in rows:
        raise ShooError(f'Recipe {name} already exists.')
    return key


def validate_name(name, *, expected=None):
    """Check the requested edit before asking for installation approval."""
    return _check_edit(_read(), name, expected)


def items():
    return sorted(_read().values(), key=lambda row: _key(row['name']))


def _get(name):
    row = _read().get(_key(name))
    if not row:
        raise ShooError(f'Recipe {name} not found.')
    return row


def _package(model):
    info = model.settings.get('package', {})
    if info.get('preview'):
        raise ShooError('Install this model from Recipes before saving a custom recipe.')
    if info:
        return runtime._version(model) | {k: info[k] for k in ('artifact', 'identity', 'revision')}
    return {}


def _stamp(model):
    # Managed files are verified against their declared digests at launch.
    # Generation paths and inode changes during a disk move are irrelevant.
    info = model.settings.get('package')
    if not info:
        return bench._stamp(model)
    if info.get('data_only'):
        binary = model.binary.stat()
        return bench._digest([binary.st_size, binary.st_mtime_ns, bench._versions(model)])
    return ''


def save(name, model, device, options, *, expected=None):
    """Create a new recipe, or update the specific revision viewed by the caller."""
    validate_name(name, expected=expected)
    package = _package(model)
    if not isinstance(options, dict):
        raise ShooError('Invalid model settings.')
    if catalog.discover(include_alternates=True).get(model.id) != model:
        raise ShooError('The installed model changed. Refresh Recipes.')
    selection.check(model, device, options)
    row = dict(name=name, model=model.id, device=device.uuid, options=options.copy(), engine=model.engine,
               package=package, stamp=_stamp(model), revision=uuid.uuid4().hex)
    if expected is not None and expected['model'] == model.id:
        if any(row[k] != expected[k] for k in ('engine', 'package', 'stamp')):
            raise ShooError('The weights or engine changed. Open Recipes to build a new recipe.')
    with runtime.locked('launch-presets'):
        rows = _read()
        key = _check_edit(rows, name, expected)
        if expected is not None:
            del rows[_key(expected['name'])]
        rows[key] = row
        runtime.write_json(_path(), dict(schema=1, presets=rows))
    return row


def remove(name, *, expected=None):
    with runtime.locked('launch-presets'):
        rows = _read()
        row = rows.pop(_key(name), None)
        if not row:
            raise ShooError(f'Recipe {name} not found.')
        if expected is not None and row != expected:
            raise ShooError('The recipe changed. Reopen it before removing.')
        runtime.write_json(_path(), dict(schema=1, presets=rows))


def _default_device(row, devices):
    if row['device'] == 'cpu':
        return gpu.cpu()
    device = next((d for d in devices if d.uuid == row['device']), None)
    if not device:
        raise ShooError(f'Device {row["device"]} unavailable. Check the original GPU or choose another target.')
    return device


def update_options(row, model, device, options, devices):
    """Editing a shared recipe on another device must preserve its default placement."""
    if row['model'] != model.id:
        raise ShooError('The recipe changed. Reopen it before saving.')
    default = device
    if row['device'] != device.uuid:
        default = _default_device(row, devices)
        selection.check(model, device, options)
        try:
            selection.check(model, default, options)
        except ShooError as exc:
            raise ShooError(f'Incompatible with the default device. Save a separate recipe. {exc}') from None
    save(row['name'], model, default, options, expected=row)
    return f'Recipe saved · {row["name"]}'


def resolve(row, devices, models=None, *, target=None):
    """Only an explicit target can override the default UUID. Keep the original row for revision checks."""
    device = _default_device(row, devices) if target is None else gpu.choose(devices, target)
    live = models is None
    if live:
        if _get(row['name']) != row:
            raise ShooError('The recipe changed. Reopen it before starting.')
        models = catalog.discover(include_alternates=True)
    model = models.get(row['model'])
    if model is None:
        raise ShooError(f'{row["model"]} is missing. Check Dependencies and the weights disk.')
    if (model.engine != row['engine'] or _package(model) != row['package']
            or live and _stamp(model) != row['stamp']):
        raise ShooError('The weights or engine changed. Review the recipe before using this version.')
    options = row['options'].copy()
    if live:
        selection.check(model, device, options)
    else:
        # Avoid projector scans and config reads while drawing the TUI.
        values = options.copy()
        if model.engine == 'ImageGen':
            values.setdefault('vram_gb', model_settings.fields(model, device)['vram_gb'].default)
        model_settings.check_device(model, device, values)
    return model, device, options


def _recipe_commands(commands, *, legacy=False):
    create = commands.add_parser('create', help='Alias for recipe create' if legacy else 'Save a model and its settings')
    create.add_argument('name')
    create.add_argument('model')
    create.add_argument('--device', required=True, help='GPU index, UUID or cpu')
    create.add_argument('--artifact', default='')
    create.add_argument('--engine', default='')
    create.add_argument('--profile', '--preset', dest='preset', metavar='ID', help='Base profile ID')
    create.add_argument('--set', dest='settings', action='append', default=[], metavar='NAME=VALUE')
    help_text = 'Alias for recipe run' if legacy else 'Run a model recipe or service/NAME'
    run = commands.add_parser('run', help=help_text)
    run.add_argument('name')
    run.add_argument('--device', help='Override the target for this launch only · GPU index, UUID or cpu')
    run.add_argument('--dry-run', action='store_true')
    run.add_argument('--trust-code', default='', metavar='SHA256')
    placement = run.add_mutually_exclusive_group()
    placement.add_argument('--replace', metavar='UNIT')
    placement.add_argument('--split', metavar='GPU:PERCENT', help='Split llama.cpp layers across two free GPUs')
    placement.add_argument('--alongside', action='store_true')
    if not legacy:
        from . import recipes
        recipes.add_catalog(commands)
        commands.add_parser('list', help='List saved models and configured services').add_argument('--json', action='store_true')
        for action in ('start', 'stop'):
            service = commands.add_parser(action, help=f'{action.title()} a configured service')
            service.add_argument('name', metavar='service/NAME')
        commands.add_parser('remove', help='Forget a recipe and keep its components').add_argument('name')


def add_cli(commands):
    recipe = commands.add_parser('recipe', help='Manage model and service recipes')
    _recipe_commands(recipe.add_subparsers(dest='operation', required=True))

    preset = commands.add_parser('preset', help='Save and restore running models across CPUs and GPUs')
    sub = preset.add_subparsers(dest='operation', required=True)
    save = sub.add_parser('save', help='Capture the current device layout')
    save.add_argument('name')
    save.add_argument('--replace', metavar='REVISION', help='Replace this revision of a saved preset')
    sub.add_parser('list', help='List device presets and saved recipes').add_argument('--json', action='store_true')
    sub.add_parser('plan', help='Preview changes without starting or stopping anything').add_argument('name')
    apply = sub.add_parser('apply', help='Preview a preset, or apply a confirmed plan')
    apply.add_argument('name')
    apply.add_argument('--confirm', metavar='FINGERPRINT', help='Approve the reviewed plan')
    apply.add_argument('--trust-code', action='append', default=[], metavar='SHA256',
                       help='Trust one reviewed code revision in isolation. Repeat for each digest.')
    forget = sub.add_parser('remove', help='Forget a preset and leave all models running')
    forget.add_argument('name')
    forget.add_argument('--expected', metavar='REVISION', help='Remove this exact preset revision')
    _recipe_commands(sub, legacy=True)


def _list(as_json, layouts=(), *, services=False):
    from .cli import output

    recipes = items()
    tools = []
    if services:
        errors = {}
        for name, srv in sorted(mcp.discover(errors=errors).items()):
            tools.append(dict(name=f'service/{name}', kind='service', transport=srv.transport,
                              description=srv.description))
        for message in errors.values():
            print(f'shoo: {message}', file=sys.stderr)
    if as_json:
        # Keep the original JSON shape for existing recipe-only scripts.
        if not layouts:
            return output(recipes + tools)
        return output([dict(row, kind='preset') for row in layouts] + [dict(row, kind='recipe') for row in recipes])
    for row in layouts:
        count = len(row['models'])
        label = 'model' if count == 1 else 'models'
        print(f'preset  {row["name"]}  {count} {label}  {row["revision"]}')
    prefix = 'recipe  ' if layouts else ''
    for row in recipes:
        print(f'{prefix}{row["name"]}  {row["model"]}  {row["device"]}')
    for row in tools:
        print(f'{row["name"]}  {row["transport"]}  {row["description"]}')


def _layout_cli(args):
    from .cli import output
    from . import layouts

    if args.operation == 'list':
        return _list(args.json, layouts.items())
    if args.operation == 'plan' or (args.operation == 'apply' and not args.confirm):
        return output(layouts.plan(args.name))
    if args.operation == 'apply':
        print(layouts.apply(args.name, expected=args.confirm, trust_codes=args.trust_code))
        return

    rows = layouts.items()
    key = _key(args.name)
    current = next((row for row in rows if _key(row['name']) == key), None)
    if args.operation == 'save':
        if current and args.replace is None:
            raise ShooError(f'Preset {args.name} exists. Review it before using --replace {current["revision"]}.')
        if args.replace is not None and (not current or args.replace != current['revision']):
            raise ShooError('Preset revision changed or missing. Check shoo preset list.')
        return output(layouts.save(layouts.capture(args.name), expected=current))

    if not rows and args.expected is None and (recipe := _read().get(key)):
        # Before device presets existed, "preset remove" deleted a recipe.
        remove(args.name, expected=recipe)
    else:
        if not current:
            raise ShooError(f'Preset {args.name} not found. Use shoo recipe remove NAME for a recipe.')
        if args.expected is not None and current['revision'] != args.expected:
            raise ShooError('Preset revision changed. Check shoo preset list.')
        if args.expected is None and key in _read():
            raise ShooError(f'This name identifies both a preset and a recipe. Use --expected {current["revision"]} '
                            'for the preset or shoo recipe remove NAME for the recipe.')
        layouts.remove(args.name, expected=current)
    print(f'{args.name} · removed')


def run_cli(args):
    from .cli import launch_options, state_label, output

    if args.action == 'preset' and args.operation not in ('create', 'run'):
        _layout_cli(args)
    elif args.operation in ('search', 'refresh', 'index'):
        from . import recipes
        return recipes.run_cli(args)
    elif args.operation == 'list':
        _list(args.json, services=True)
    elif args.operation in ('start', 'stop') or args.operation == 'run' and args.name.startswith('service/'):
        kind, _, name = args.name.partition('/')
        if kind != 'service' or not mcp.NAME_RE.fullmatch(name):
            raise ShooError('Choose a service/NAME from shoo recipe list.')
        if args.operation == 'run' and (args.device or args.split or args.alongside or args.replace or args.trust_code):
            raise ShooError('Model launch options do not apply to a service.')
        if args.operation == 'stop':
            mcp.stop(name)
            print(f'{args.name} · stopped')
        elif args.operation == 'run' and args.dry_run:
            service = mcp._server(name)
            output(dict(name=args.name, kind='service', transport=service.transport, unit=service.unit,
                        endpoint=service.endpoint, managed=service.managed, revision=service.recipe_revision))
        else:
            print(f'{args.name} · {mcp.start(name)["state"]}')
    elif args.operation == 'remove':
        remove(args.name, expected=_get(args.name))
        print(f'{args.name} · removed')
    elif args.operation == 'create':
        device = gpu.cpu() if args.device == 'cpu' else gpu.choose(gpu.read()[0], args.device)
        model = selection.resolve(args.model, device, artifact=args.artifact, engine=args.engine, installed_only=True)
        save(args.name, model, device, launch_options(model, device, args))
        print(f'{args.name} · {model.id} · {device.label}')
    else:
        row = _get(args.name)
        target = 'cpu' if args.device and args.device.lower() == 'cpu' else args.device
        requested = row['device'] if target is None else target
        devices = [] if requested == 'cpu' else gpu.read()[0]
        model, device, options = resolve(row, devices, target=target)
        extra = {}
        records = runtime.status_records() if args.dry_run or args.split else {}
        if args.split:
            extra['split'] = split.parse(args.split, devices)
            split.check(model, device, extra['split'], options, records)
        if args.dry_run:
            port = runtime.preview_port(model, device, records, args.replace, options)
            argv, _, _, _, timeout = runtime.launch_plan(model, device, port, options, **extra)
            output(row | dict(device=device.uuid, default_device=row['device'], args=argv, port=port, timeout=timeout,
                              split=split.describe(device, extra['split']) if extra else None,
                              trust_code=isolation.fingerprint(model, device)))
        else:
            record = runtime.start(model, device, options=options, replace=args.replace,
                                   alongside=args.alongside, trust_code=args.trust_code, preset_name=row['name'], **extra)
            print(f'{row["name"]} · {device.label} · {state_label(record)} · {record["endpoint"]}')
    return 0
