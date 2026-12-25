from dataclasses import asdict

import argparse
import shutil
import html
import json
import sys

from . import model_settings, resources, selection, isolation, packages, presets, sources, gateway, runtime, catalog
from . import distribution, __version__, transfers, ShooError, generate, recipes, doctor, bench, split, refs, mcp, gpu

STATUS = {'active': 'ready', 'activating': 'loading', 'deactivating': 'stopping',
          'failed': 'failed', 'inactive': 'stopped', 'unknown': 'unknown'}


def value(number, suffix, precision=0):
    return '—' if number is None else f'{number:.{precision}f}{suffix}'


def current(*, health=False):
    devices, error = gpu.read()
    records = runtime.status_records(health=True) if health else runtime.status_records()
    if 'cpu' in records:
        devices.append(gpu.cpu())
    return devices, error, records


def state_label(record):
    if record.get('busy'):
        return 'busy'
    if record['state'] == 'active':
        if record.get('ready') is False:
            return 'unresponsive'
        if record.get('loaded') is False:
            return 'unloaded'
    return STATUS.get(record['state'], record['state'])


def output(data):
    print(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False))


def launch_options(model, device, args):
    options = (model_settings.preset(model, device, args.preset) if args.preset
               else runtime.model_options(model, device))
    schema = model_settings.fields(model, device)
    for setting in args.settings:
        name, sep, text = setting.partition('=')
        if not sep or name not in schema:
            raise ShooError(f'Use name=value. Available settings: {", ".join(schema)}')
        options[name] = schema[name].parse(text)
    model_settings.validate(schema, options)
    return options


def waybar():
    try:
        devices, error, records = current()
    except (OSError, ValueError, ShooError) as exc:
        devices, error, records = [], str(exc), {}
    entries = [record for record in records.values() if record['state'] in runtime.ACTIVE]
    ready = sum(record['state'] == 'active' for record in entries)
    if error or any(record['state'] == 'failed' for record in records.values()):
        level = 'error'
    elif any(record['state'] == 'activating' for record in entries):
        level = 'loading'
    else:
        level = 'running' if ready else 'idle'
    label = f'󰢮  {ready}/{len(devices)}' if devices else '󰢮  —'
    hints = ['Shoo · local models', f'API · {gateway.gateway_endpoint()}']
    for device in devices:
        assigned = runtime.on_device(records, device)
        hints.append('\nCPU' if device.uuid == 'cpu' else f'\nGPU {device.index} · {device.label}')
        for record in assigned:
            hints.append(f'{record["label"]} · {state_label(record)}')
            if record['state'] == 'active':
                hints.append(record['endpoint'])
        if not assigned:
            hints.append('Idle')
        if device.uuid == 'cpu':
            continue
        used = value(device.used / 1024 if device.used is not None else None, '', 1)
        total = value(device.total / 1024 if device.total else None, ' GiB', 1)
        hints.append(f'VRAM {used} / {total}  ·  {value(device.draw, " W")} / {value(device.limit, " W")}')
    if error:
        hints.append(f'\n{error}')
    hints.append('\nClick to open Shoo')
    print(json.dumps({'text': label, 'tooltip': html.escape('\n'.join(hints)), 'class': level}, ensure_ascii=False))


def parser():
    cli = argparse.ArgumentParser(prog='shoo', description='Manage local models and devices')
    cli.add_argument('--version', action='version', version=f'shoo {__version__}')
    commands = cli.add_subparsers(dest='action', metavar='COMMAND')
    commands.add_parser('tui', help='Open the terminal interface')
    listing = commands.add_parser('list', help='List local models')
    listing.add_argument('--variants', action='store_true', help='Show every installed build and artifact')
    status = commands.add_parser('status', help='Show models and devices')
    status.add_argument('--json', action='store_true')
    start = commands.add_parser('start', help='Start or replace a model on a device')
    start.add_argument('model')
    start.add_argument('gpu', help='GPU index, UUID or cpu')
    placement = start.add_mutually_exclusive_group()
    placement.add_argument('--alongside', action='store_true', help='Add a model without stopping existing instances')
    placement.add_argument('--split', metavar='GPU:PERCENT', help='Assign this share of llama.cpp layers to a second free GPU')
    start.add_argument('--install', action='store_true', help='Install missing components before starting')
    start.add_argument('--trust', default='', metavar='SHA256', help='Approve the reviewed package build')
    start.add_argument('--expected', default='', metavar='SHA256', help='Pin the installation fingerprint')
    placement.add_argument('--replace', metavar='UNIT', help='Confirm replacement of the specified unit')
    start.add_argument('--trust-code', default='', metavar='SHA256', help='Trust this code revision in isolation')
    start.add_argument('--dry-run', action='store_true', help='Check the launch plan without starting a process')
    profiles = commands.add_parser('presets', help='Show model profiles and device settings')
    profiles.add_argument('model')
    profiles.add_argument('gpu')
    for item in (start, profiles):
        item.add_argument('--artifact', default='', help='Override the package artifact')
        item.add_argument('--engine', default='', help='Override the package engine build')
        item.add_argument('--profile', '--preset', dest='preset', metavar='ID', help='Model profile ID')
        item.add_argument('--set', dest='settings', action='append', default=[], metavar='NAME=VALUE')
    profiles.add_argument('--save', action='store_true', help='Save settings for this device')
    commands.add_parser('instances', help='List instances, units, readiness and PIDs as JSON')
    commands.add_parser('resources', help='Show resources, memory and processes as JSON')
    generate.add_cli(commands)
    doctor.add_cli(commands)
    distribution.add_cli(commands)
    packages.add_cli(commands)
    refs.add_cli(commands)
    recipes.add_cli(commands)
    presets.add_cli(commands)
    sources.add_cli(commands)
    bench.add_cli(commands)
    start.add_argument('--wait', nargs='?', const=500., type=float, metavar='SECONDS')
    for name, description in (('stop', 'Stop a model on a device'), ('logs', 'Show engine logs')):
        command = commands.add_parser(name, help=description)
        command.add_argument('gpu')
        command.add_argument('--instance', help='Select a specific instance ID or unit')
        if name == 'logs':
            command.add_argument('-n', '--lines', type=int, default=30)
    power = commands.add_parser('power', help='Set a persistent GPU power limit')
    power.add_argument('gpu')
    power.add_argument('watts', metavar='WATTS|default')
    image = commands.add_parser('image', help='Generate an image using a running ImageGen model')
    image.add_argument('prompt', nargs='+', help='Image prompt or - for stdin')
    image.add_argument('--instance', help='ImageGen instance ID from shoo instances')
    image.add_argument('-o', '--output', help='Output PNG file or directory')
    image.add_argument('-W', '--width', type=int, default=1024, help='Width in pixels (256..1536, multiple of 16)')
    image.add_argument('-H', '--height', type=int, default=1024, help='Height in pixels (256..1536, multiple of 16)')
    image.add_argument('-s', '--seed', type=int, default=-1, help='Seed (-1 for random)')
    image.add_argument('--timeout', type=float, default=600.0, help='Generation timeout in seconds')
    image.add_argument('--json', action='store_true', help='Print JSON')
    commands.add_parser('waybar', help='Print Waybar JSON')
    gw = commands.add_parser('gateway', help='Start the local API and MCP gateway')
    gw.add_argument('--host', help='Loopback address (default from config.toml)')
    gw.add_argument('--port', type=int, help='Port (default from config.toml)')
    commands.add_parser('restore-power', help='Apply saved power limits')
    commands.add_parser('session-init', help='Restore power limits and autostart services')
    mcp_cmd = commands.add_parser('mcp', help='Manage MCP servers')
    mcp_sub = mcp_cmd.add_subparsers(dest='mcp_action', metavar='ACTION')
    mcp_status = mcp_sub.add_parser('status', help='Show MCP server status')
    mcp_status.add_argument('--json', action='store_true')
    for sub_name, sub_help in (
        ('start', 'Start an MCP server or all'),
        ('stop', 'Stop an MCP server or all'),
        ('restart', 'Restart an MCP server or all'),
    ):
        sub_p = mcp_sub.add_parser(sub_name, help=sub_help)
        sub_p.add_argument('target', nargs='?', default='all')
    mcp_logs = mcp_sub.add_parser('logs', help='Show MCP server logs')
    mcp_logs.add_argument('target')
    mcp_logs.add_argument('-n', '--lines', type=int, default=40)
    return cli


def watts(text):
    if text == 'default':
        return text
    try:
        return int(text)
    except ValueError:
        raise ShooError('Enter whole watts or default.') from None


def logs(record, lines):
    return runtime.command(['journalctl', '--user', '-u', record['unit'], '-n', str(lines),
                            '--no-pager', '-o', 'cat'], timeout=5).stdout


def main():
    if not sys.stderr.isatty() or sys.argv[1:2] in ([], ['tui'], ['_run']):
        return dispatch()

    def progress(item):
        width = shutil.get_terminal_size().columns - 1
        finish = '\r\033[K' if item.done == item.total else ''
        print('\r\033[K' + item.format(width), end=finish, file=sys.stderr, flush=True)

    with transfers.Transfer(callback=progress):
        return dispatch()


def dispatch():
    try:
        if sys.argv[1:2] == ['_run']:
            model, device, port, unit, *payload = sys.argv[2:]
            options = json.loads(payload[0]) if payload else None
            extra = {}
            if len(payload) > 3:
                placement = json.loads(payload[3])
                if not isinstance(placement, list) or len(placement) != 2 or not isinstance(placement[0], str):
                    raise ShooError('Invalid split assignment.')
                extra['split'] = gpu.choose(gpu.read()[0], placement[0]), placement[1]
            return runtime.serve(model, device, int(port), unit, options,
                                 payload[1] if len(payload) > 1 else '', json.loads(payload[2]) if len(payload) > 2 else None, **extra)
        argv = sys.argv[1:]
        # Keep the prompt optional, including after options in "test image -o file PROMPT".
        if len(argv) >= 2 and argv[0] == 'test' and argv[1] in ('text', 'image'):
            argv[1] = '--' + argv[1]
        args = parser().parse_args(argv)
        if args.action in (None, 'tui'):
            if not sys.stdin.isatty() or not sys.stdout.isatty():
                raise ShooError('Open a terminal to use the TUI. Run shoo --help for commands.')
            from .tui import run
            return run()
        if args.action == 'test':
            return generate.run_cli(args)
        if args.action == 'doctor':
            return doctor.run_cli(args)
        if args.action in ('update', 'uninstall'):
            return distribution.run_cli(args)
        if args.action == 'run':
            return recipes.run_cli(args)
        if args.action == 'install':
            if (args.reference.startswith('https://') or args.reference.startswith('github/') and args.reference.endswith('.toml')
                    or args.reference.endswith('.toml') and not args.reference.startswith(('hf/', 'shoo/', 'github/'))
                    and recipes.portable_file(args.reference)):
                if args.package or args.artifact or args.quant or args.engine:
                    raise ShooError('Choose components in the recipe document.')
                return recipes.run_cli(args, launch=False)
            return refs.run_cli(args)
        if args.action == 'registry':
            return sources.run_cli(args)
        if args.action in ('recipe', 'preset'):
            return presets.run_cli(args)
        if args.action == 'package':
            return packages.run_cli(args)
        if args.action == 'bench':
            return bench.run_cli(args)
        if args.action == 'instances':
            output(runtime.instances(health=True))
            return 0
        if args.action == 'resources':
            resources.cpu()
            devices, error = gpu.read()
            records = runtime.instances(health=True)
            stats = resources.overview(devices, records)
            stats['allocations'] = [dict(g, device=g['device'].uuid) for g in
                                    resources.allocations([*devices, gpu.cpu()], records, stats)]
            if error:
                stats['errors'].append(error)
            output(stats)
            return 0
        if args.action == 'waybar':
            waybar()
            return 0
        if args.action == 'gateway':
            return gateway.serve(host=args.host, port=args.port)
        if args.action == 'restore-power':
            runtime.restore_power()
            return 0
        if args.action == 'session-init':
            runtime.session_init()
            return 0
        if args.action == 'mcp':
            sub = args.mcp_action or 'status'
            if sub == 'status':
                records = mcp.status_records(mcp_only=True)
                if getattr(args, 'json', False):
                    print(json.dumps(records, ensure_ascii=False, indent=2))
                else:
                    if not records:
                        print('No MCP recipes found. Add a personal service recipe or install an MCP package.')
                    for item in records.values():
                        mark = 'ok' if item['healthy'] else 'down'
                        print(f'{item["name"]:<12} {item["state"]:<10} {mark:<5} {item["endpoint"]}')
                return 0
            if sub == 'start':
                items = mcp.start_all() if args.target == 'all' else [mcp.start(args.target, mcp_only=True)]
                for item in items:
                    mark = 'ok' if item.get('healthy') else item.get('error', 'down')
                    print(f'{item["name"]:<12} {item.get("state", "?"):<10} {mark:<5} {item.get("endpoint", "")}')
                return 0
            if sub == 'stop':
                if args.target == 'all':
                    mcp.stop_all()
                else:
                    mcp.stop(args.target, mcp_only=True)
                return 0
            if sub == 'restart':
                targets = mcp.mcp_names() if args.target == 'all' else [args.target]
                for name in targets:
                    item = mcp.restart(name, mcp_only=True)
                    mark = 'ok' if item.get('healthy') else 'down'
                    print(f'{item["name"]:<12} {item["state"]:<10} {mark:<5} {item["endpoint"]}')
                return 0
            if sub == 'logs':
                print(mcp.logs(args.target, args.lines, mcp_only=True), end='')
                return 0
        if args.action == 'list':
            seen = set()
            for model in catalog.discover(include_alternates=args.variants).values():
                name = selection.package_id(model)
                if args.variants:
                    print(f'{model.id:<53} {model.engine:<10} {model.label}')
                elif name not in seen:
                    print(f'{name:<42} {selection.label(model)}')
                    seen.add(name)
            return 0
        if args.action == 'image':
            from . import image
            prompt = sys.stdin.read() if args.prompt == ['-'] else ' '.join(args.prompt)
            result = image.generate(
                prompt,
                record=image.active_service(instance=args.instance),
                output=args.output,
                width=args.width,
                height=args.height,
                seed=args.seed,
                timeout=args.timeout,
            )
            if args.json:
                print(json.dumps(result, ensure_ascii=False, indent=2))
            else:
                parts = [result['path'], f'{result["width"]}×{result["height"]}', f'seed {result["seed"]}']
                if result['label']:
                    parts.append(result['label'])
                print('  ·  '.join(parts))
            return 0
        devices, error, records = current(health=args.action == 'status')
        if args.action == 'status':
            if args.json:
                print(json.dumps({'gpus': [asdict(d) for d in devices if d.uuid != 'cpu'], 'models': records,
                                  'gateway': gateway.gateway_endpoint(), 'error': error},
                                 ensure_ascii=False, indent=2))
            else:
                print(f'Gateway  {gateway.gateway_endpoint()}')
                for device in devices:
                    if device.uuid == 'cpu':
                        print('CPU')
                    else:
                        print(f'{device.index}  {device.label:<9}  {device.uuid}  '
                              f'{value(device.used, " MiB")} / {value(device.total, " MiB")}  ·  '
                              f'{value(device.draw, " W")} / {value(device.limit, " W")}')
                    for model in runtime.on_device(records, device):
                        print(f'   {model["label"]}  ·  {state_label(model)}  ·  {model["endpoint"]}  {model["unit"]}')
                if error:
                    print(error, file=sys.stderr)
            return 0
        device = gpu.choose(devices, args.gpu)
        if args.action in ('start', 'presets'):
            model = selection.resolve(args.model, device, artifact=args.artifact, engine=args.engine)
            options = launch_options(model, device, args)
            info = model.settings.get('package', {})
            extra, placement = {}, None
            if args.action == 'start' and args.split:
                placement = split.parse(args.split, devices)
                split.check(model, device, placement, options, records)
                extra['split'] = placement
            if args.action == 'start' and info.get('preview'):
                selection.check(model, device, options)
                operation = selection.plan(info['id'], device, artifact=info['artifact'], engine=info['engine'])
                if args.dry_run:
                    output(dict(model=model.id, gpu=device.uuid, options=options, install=operation,
                                split=split.describe(device, placement) if placement else None))
                    return 0
                if not args.install:
                    raise ShooError(f'Missing components for {args.model}. Review the plan with --dry-run, '
                                    'then use --install and the requested approval.')
                if args.trust != operation['trust'] or args.expected and args.expected != operation['fingerprint']:
                    raise ShooError('Review the current --dry-run result and approve the exact build with --trust.')
                selection.install(operation)
                model = selection.resolve(model.id, device, installed_only=True)
            if args.action == 'presets':
                schema = model_settings.fields(model, device)
                if args.save:
                    runtime.save_model_options(model, device, options, reset=True)
                output({'profiles': model_settings.profiles(model, device), 'options': options,
                        'fields': {k: {'default': v.default, 'hint': v.hint} for k, v in schema.items()}})
                return 0
            if args.dry_run:
                port = runtime.preview_port(model, device, records, args.replace, options)
                argv, env, _, _, timeout = runtime.launch_plan(model, device, port, options, **extra)
                keys = ('CUDA_VISIBLE_DEVICES', 'MAX_LEN', 'MAX_SEQS', 'GPU_UTIL', 'VISION', 'VISION_OFFLOAD',
                        'WHISPER_DEVICE', 'WHISPER_COMPUTE_TYPE', 'IMAGEGEN_OFFLOAD', 'IMAGEGEN_VRAM_GB')
                output(dict(memory=resources.estimate(model, device, options), model=model.id, gpu=device.uuid, options=options, port=port, args=argv, timeout=timeout,
                            env={key: env[key] for key in keys if key in env},
                            split=split.describe(device, placement) if placement else None,
                            capabilities=catalog.capabilities(model, options), trust_code=isolation.fingerprint(model, device)))
                return 0
            record = runtime.start(model, device, options=options, replace=args.replace, trust_code=args.trust_code,
                                   alongside=args.alongside, **extra)
            if args.wait is not None:
                record = runtime.wait(record, args.wait)
            print(f'{model.label} · {device.label} · {STATUS.get(record["state"], record["state"])} · {record["endpoint"]}')
        elif args.action in ('stop', 'logs'):
            record = runtime.selected_record(records, device, args.instance)
            if not record:
                if args.instance or args.action == 'logs':
                    raise ShooError(f'No matching instance on {device.label}.')
            elif args.action == 'stop':
                runtime.stop(device, expected=record['unit'])
            else:
                print(logs(record, args.lines), end='')
        elif args.action == 'power':
            applied = runtime.limit(device, watts(args.watts))
            print(f'{device.label} · {applied:g} W')
    except (ShooError, OSError, ValueError, KeyError) as exc:
        if (task := transfers.current()) and task.snapshot():
            print(file=sys.stderr)
        print(f'shoo: {exc}', file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
    return 0
