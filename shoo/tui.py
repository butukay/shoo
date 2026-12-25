from concurrent.futures import ThreadPoolExecutor, Future
from unicodedata import category, east_asian_width, normalize
from urllib.parse import urlsplit
from functools import partial

import threading
import curses
import time
import json
import os
import re

from . import model_settings, resources, selection, isolation, packages, presets, runtime, library, catalog
from .cli import ShooError, state_label, current, logs, value, watts
from . import recipe_info, transfers, recipes, storage, layouts, split, bench, mcp, gpu
from .recipe_info import size as disk_size

TEXT, SOFT, MUTED, EDGE, ACCENT, OK, BUSY, ERROR = range(1, 9)
SELECT, FOCUS, EMPHASIS = 9, 10, 11
ROW, ROW_FOCUS, TRACK = 12, 13, 14
THEMES = ('terminal', 'graphite', 'paper')
THEME_KEYS = (curses.KEY_F4, ord(','))
# Foreground, secondary text, hints, rails, accent, error, canvas and selection.
# Use color pairs only. Redefining palette slots changes the terminal itself.
PALETTES = {
    'graphite': ((253, 250, 245, 237, 183, 217, 233, 236),
                 (0xdedde4, 0xb5b4bf, 0x898893, 0x36353d, 0xc4b5ef, 0xeda8b0, 0x121215, 0x27262f)),
    'paper': ((235, 239, 242, 250, 61, 124, 255, 253),
              (0x272632, 0x484754, 0x686676, 0xcac9d3, 0x5e4d8c, 0xa52946, 0xf6f5f2, 0xe4e0ee)),
}
STYLES = {}
SYMBOLS = {'cursor': '›', 'active': '●'}
SIMPLE_SYMBOLS = {'cursor': '>', 'active': '*'}

KEY_LAYOUT = str.maketrans('йцукенгшщзхъфывапролджэячсмитьбю', "qwertyuiop[]asdfghjkl;'zxcvbnm,.")
ESC = 27
UP = (curses.KEY_UP, ord('k'))
DOWN = (curses.KEY_DOWN, ord('j'))
ENTER = (10, 13, curses.KEY_ENTER)
BACKSPACE = (8, 127, curses.KEY_BACKSPACE)
FAILURES = (ShooError, OSError, ValueError, KeyError)

PAGES = ('Resources', 'Recipes', 'Dependencies', 'Benchmarks')
RESOURCES, LIBRARY, PACKAGES, BENCHMARKS = range(4)
MIN_HEIGHT, MIN_WIDTH = 19, 45
DIALOG_WIDTH = 100
LEFT, SIDES = 3, 5


def saved_theme():
    try:
        name = runtime.read_json(catalog.CONFIG.with_name('theme.json'), None)
    except (OSError, ValueError):
        return 'terminal'
    return name if name in THEMES else 'terminal'


def apply_theme(window, name):
    colored = curses.has_colors()
    if name == 'terminal' or not colored or curses.COLORS < 256:
        # Pair zero follows the emulator, including a transparent background.
        accent = curses.A_BOLD
        error = curses.A_BOLD
        if colored and curses.COLORS >= 8:
            try:
                curses.use_default_colors()
                curses.init_pair(ACCENT, curses.COLOR_MAGENTA, -1)
                curses.init_pair(ERROR, curses.COLOR_RED, -1)
                accent = curses.color_pair(ACCENT)
                error = curses.color_pair(ERROR)
            except curses.error:
                pass
        STYLES.update({TEXT: 0, SOFT: 0, MUTED: curses.A_DIM, EDGE: curses.A_DIM,
                       ACCENT: accent, OK: 0, BUSY: 0, ERROR: error,
                       SELECT: curses.A_BOLD, FOCUS: accent | curses.A_BOLD})
    else:
        indexed, direct = PALETTES[name]
        text, soft, muted, rail, accent, error, canvas, band = direct if curses.COLORS >= 1 << 24 else indexed
        for key, fg in ((TEXT, text), (SOFT, soft), (MUTED, muted), (EDGE, rail), (ACCENT, accent),
                        (ERROR, error), (SELECT, text), (FOCUS, accent)):
            curses.init_pair(key, fg, band if key in (SELECT, FOCUS) else canvas)
            STYLES[key] = curses.color_pair(key)
        STYLES[FOCUS] |= curses.A_BOLD
        STYLES[OK], STYLES[BUSY] = STYLES[TEXT], STYLES[SOFT]
    STYLES.update({ROW: STYLES[SELECT], ROW_FOCUS: STYLES[FOCUS], TRACK: STYLES[EDGE]})
    if name == 'terminal' and colored and curses.COLORS >= 8 and curses.COLOR_PAIRS > TRACK:
        # Use the terminal's own neutral colors for a single highlighted row.
        light = os.environ.get('COLORFGBG', '').split(';')[-1] in ('7', '15')
        ink, band = (0, 7) if light else (7, 0)
        try:
            for slot, fg, bg in ((ROW, ink, band), (ROW_FOCUS, curses.COLOR_MAGENTA, band), (TRACK, band, -1)):
                curses.init_pair(slot, fg, bg)
                STYLES[slot] = curses.color_pair(slot)
        except curses.error:
            pass
    STYLES[EMPHASIS] = STYLES[TEXT] | curses.A_BOLD
    window.bkgdset(' ', STYLES[TEXT])
    window.clear()


def theme_bar(window, selected):
    height, width = window.getmaxyx()
    left = 4 if width >= 68 else 2
    x = left
    for name in THEMES:
        active = name == selected
        label = f'[{name.title()}]' if active else name.title()
        draw(window, height - 2, x, label, ACCENT if active else MUTED)
        x += len(label) + 3
    draw(window, height - 1, left, '← → preview    Enter save    Esc cancel', SOFT)


def clean(text):
    text = re.sub(r'\x1b\[[0-?]*[ -/]*[@-~]', '', str(text)).expandtabs(4)
    return ''.join(char if char.isprintable() else ' ' for char in text)


def cells(text):
    return sum(0 if category(char) in ('Mn', 'Me') else 2 if east_asian_width(char) in 'WF' else 1 for char in text)


def crop(text, width, start=0):
    result = ''
    position = 0
    for char in text:
        size = cells(char)
        if position + size > start + width:
            break
        if position >= start:
            result += char
        elif position + size > start:
            result += ' '
        position += size
    return result


def fit(text, width):
    text = clean(text)
    return text if cells(text) <= width else crop(text, max(0, width - 1)) + '…' * (width > 0)


def wrap(text, width, limit=None):
    text = clean(text).rstrip()
    rows = []
    width = max(2, width)
    while text:
        if limit and len(rows) == limit - 1:
            return [*rows, fit(text, width)]
        part = crop(text, width)
        space = part.rfind(' ') + 1
        if len(part) < len(text) and space > len(part) // 2:
            part = part[:space]
        rows.append(part)
        text = text[len(part):]
    return rows or ['']


def draw(window, row, column, text, color=TEXT):
    height, width = window.getmaxyx()
    if not 0 <= row < height or not 0 <= column < width - 1:
        return
    try:
        window.addstr(row, column, crop(clean(text), width - column - 1), STYLES[color])
    except curses.error:
        pass


def line(left='', right='', color=TEXT, side=TEXT, mark=False):
    return left, right, color, side, mark


def draw_line(window, row, left, width, content):
    text, right, color, side, mark = content
    inner = width - SIDES
    right = fit(right, inner - min(cells(clean(text)), inner // 2) - 2)
    text = fit(text, inner - (cells(right) + 2 if right else 0))
    if mark:
        draw(window, row, left + 1, ' ' * (width - 2), SELECT)
        draw(window, row, left + 1, '▎' if SYMBOLS['cursor'] == '›' else '>', FOCUS)
        color, side = SELECT, SELECT
    draw(window, row, left + LEFT, text, color)
    draw(window, row, left + width - 2 - cells(right), right, side)


def hint_rows(hints, width):
    gap = 2 if width < 60 else 3
    rows = [[]]
    used = 0
    for key, label in hints:
        size = cells(f'{key} {label}')
        if rows[-1] and used + size > width:
            rows.append([])
            used = 0
        rows[-1].append((used, key, label))
        used += size + gap
    return rows


def draw_hints(window, top, left, rows):
    for row, hints in enumerate(rows, top):
        for offset, key, label in hints:
            draw(window, row, left + offset, key, TEXT)
            draw(window, row, left + offset + cells(key) + 1, label, MUTED)


def begin(window, leave):
    """Disable all actions while the terminal is too small to show their context."""
    height, width = window.getmaxyx()
    window.erase()
    if height >= MIN_HEIGHT and width >= MIN_WIDTH:
        return True
    lines = (f'Minimum size {MIN_WIDTH}×{MIN_HEIGHT}', f'Current size {width}×{height}', leave)
    for row, text in enumerate(lines, max(0, (height - len(lines)) // 2)):
        draw(window, row, max(0, (width - cells(text)) // 2), text, MUTED if row else TEXT)
    return False


def keypress(window, visible=True, blind=(ESC,), *, typing=False):
    window.refresh()
    try:
        key = window.get_wch()
    except curses.error:
        return -1
    if isinstance(key, str):
        if typing and key.isprintable():
            return key if visible else -1
        normalized = key.lower().translate(KEY_LAYOUT)
        key = ord(normalized) if len(normalized) == 1 else -1
    if key == curses.KEY_RESIZE:
        window.clear()
        return -1
    return key if visible or key in blind else -1


def dialog(window, title, lines, hints, side='', width=DIALOG_WIDTH):
    visible = begin(window, 'Esc back')
    if visible:
        height, cols = window.getmaxyx()
        width = min(cols, width)
        hints = hint_rows(hints, cols - SIDES)
        first_row = int(height >= 24 and len(lines) < height - 5)
        draw_line(window, first_row, 0, width, line(title, side, EMPHASIS, MUTED))
        page = height - len(hints) - 3 - first_row
        cursor = next((i for i, item in enumerate(lines) if item[-1]), 0)
        first = min(max(0, cursor - page + 2), max(0, len(lines) - page))
        for row, content in enumerate(lines[first:first + page], first_row + 2):
            draw_line(window, row, 0, width, content)
        draw_hints(window, height - len(hints), LEFT, hints)
    return keypress(window, visible)


def choose(window, title, lines, options, cursor=0, side=''):
    while True:
        choices = [line(option, color=ACCENT if index == cursor else TEXT, mark=index == cursor)
                   for index, option in enumerate(options)]
        key = dialog(window, title, [*lines, *choices],
                     (('↑↓', 'select'), ('enter', 'confirm'), ('esc', 'back')), side)
        if key == ESC:
            return None
        if key in ENTER:
            return cursor
        if key in UP:
            cursor = (cursor - 1) % len(options)
        elif key in DOWN:
            cursor = (cursor + 1) % len(options)


def confirm_replace(window, record, model, device):
    if record['model'] == model.id:
        lines = [line(record['label']), line(), line('This will interrupt active requests.', color=BUSY), line()]
        return choose(window, 'Restart model', lines, ('Keep running', 'Restart'),
                      side=device.label) == 1

    lines = [line('Current', record['label'], MUTED), line('New', model.label, MUTED), line(),
             line('The current model will stop.', color=BUSY), line()]
    return choose(window, 'Replace model', lines, ('Keep current model', 'Stop and replace'),
                  side=device.label) == 1


def input_power(window, device):
    if device.limit is None or device.minimum is None or device.maximum is None:
        raise ShooError('The driver does not support power limits.')
    digits = error = ''
    while True:
        key = dialog(window, 'Power limit', [
            line('Current', f'{device.limit:g} W', MUTED),
            line('Range', f'{device.minimum:g}–{device.maximum:g} W', MUTED),
            line('default', value(device.default, ' W'), MUTED),
            line(), line(f'{digits}_ W', color=ACCENT, mark=True), line(error, color=ERROR),
        ], (('enter', 'apply'), ('d', 'default'), ('esc', 'back')), device.label)
        if key == ESC:
            return None
        if key == ord('d'):
            return 'default'
        if key in ENTER and digits:
            requested = watts(digits)
            if device.minimum <= requested <= device.maximum:
                return requested
            error = 'Outside the supported range.'
        elif key in BACKSPACE:
            digits, error = digits[:-1], ''
        elif ord('0') <= key <= ord('9') and len(digits) < 4:
            digits, error = digits + chr(key), ''


def setting_value(value):
    return 'GPU default' if value is None else str(value)


def field_hint(field):
    if field.choices:
        return field.hint
    return f'min {field.minimum}' + (f', max {field.maximum}' if field.maximum is not None else '')


def edit_field(window, field, current_value):
    if field.choices:
        cursor = field.choices.index(current_value) if current_value in field.choices else 0
        selected = choose(window, field.label, [], field.choices, cursor)
        return None if selected is None else field.choices[selected]

    text = error = ''
    while True:
        key = dialog(window, field.label, [
            line('Current', setting_value(current_value), MUTED), line('Range', field_hint(field), MUTED),
            line(), line(f'{text}_', color=ACCENT, mark=True), line(error, color=ERROR),
        ], (('enter', 'confirm'), ('esc', 'back')))
        if key == ESC:
            return None
        if key in ENTER:
            try:
                return field.parse(text) if text else None
            except ShooError:
                error = 'Invalid value.'
        elif key in BACKSPACE:
            text, error = text[:-1], ''
        elif 0 <= key < 128 and chr(key) in '-0123456789.,' and len(text) < 24:
            text, error = text + chr(key), ''


def show_model_settings(window, model, device, preset=None, devices=()):
    schema = model_settings.fields(model, device)
    original = preset['options'] if preset else runtime.model_options(model, device)
    keys = list(schema)
    changes = {}
    cursor = scroll = 0
    error = ''
    hints = ('↑↓', 'select'), ('enter', 'edit'), ('del', 'reset'), ('s', 'save'), ('esc', 'back')
    while True:
        height, width = window.getmaxyx()
        inner = min(DIALOG_WIDTH, width - 2) - SIDES
        page = max(1, height - 9 - len(hint_rows(hints, inner)))
        scroll = max(0, min(cursor, max(scroll, cursor - page + 1)))

        lines = [line(f'{model.label} · {model.engine}', color=SOFT), line()]
        for index, name in enumerate(keys[scroll:scroll + page], scroll):
            field = schema[name]
            custom = changes.get(name, original.get(name))
            shown = setting_value(field.default if custom is None else custom)
            label = field.label + ' *' * (name in changes)
            if custom is None and inner >= 56:
                shown = f'default  {shown:>14}'
            focused = index == cursor
            lines.append(line(label, shown, ACCENT if focused else TEXT,
                              ACCENT if focused else MUTED if custom is None else TEXT, focused))

        name = keys[cursor]
        field = schema[name]
        custom = changes.get(name, original.get(name))
        standard = 'default' if custom is None else f'default {setting_value(field.default)}'
        status = error or ('* unsaved changes' if changes else 'Changes apply on the next launch.')
        lines += [line(), line(field_hint(field), standard, MUTED, MUTED),
                  line(status, color=ERROR if error else BUSY if changes else MUTED)]

        key = dialog(window, 'Settings', lines, hints, device.label if device else '')
        if key == -1:
            continue
        error = ''
        save = key == ord('s')
        if key == ESC:
            if not changes:
                return False
            answer = choose(window, 'Unsaved changes', [line(model.label, color=SOFT), line()],
                            ('Keep editing', 'Save and exit', 'Discard changes'))
            if answer == 2:
                return False
            save = answer == 1

        if save:
            try:
                if changes and preset:
                    options = {k: v for k, v in (original | changes).items() if v is not None}
                    presets.update_options(preset, model, device, options, devices)
                elif changes:
                    runtime.save_model_options(model, device, changes, expected=original)
                return bool(changes)
            except FAILURES as exc:
                error = f'Could not save: {exc}'
        elif key in UP:
            cursor = max(0, cursor - 1)
        elif key in DOWN:
            cursor = min(len(keys) - 1, cursor + 1)
        elif key == curses.KEY_DC:
            if name in original:
                changes[name] = None
            else:
                changes.pop(name, None)
        elif key in ENTER:
            updated = edit_field(window, field, field.default if custom is None else custom)
            if updated is not None:
                if original.get(name) == updated:
                    changes.pop(name, None)
                else:
                    changes[name] = updated


def viewer(window, title, source, *, end=False, approve='', approve_key='y', files=''):
    scroll = None if end else 0
    while True:
        height, width = window.getmaxyx()
        page = max(1, height - 5)
        rows = [part for text in str(source).splitlines() for part in wrap(text, width - SIDES)] or ['No data']
        last = max(0, len(rows) - page)
        position = last if scroll is None else min(scroll, last)
        hints = [('↑↓', 'scroll'), ('esc', 'back')]
        ready = bool(approve and position == last)
        if files:
            hints.insert(0, ('I', 'files'))
        if approve:
            hints.insert(0, (approve_key, approve) if ready else ('End', 'review and confirm'))
        key = dialog(window, title, [line(text) for text in rows[position:position + page]], hints,
                     f'{min(len(rows), position + page)}/{len(rows)}', width)
        if key in (ESC, ord('q'), ord('l')):
            return False
        if key == ord('i') and files:
            viewer(window, 'Files and SHA-256', files)
        if key == ord(approve_key) and ready:
            return True
        if key in UP or key == curses.KEY_PPAGE:
            scroll = max(0, position - (1 if key in UP else page))
        if key in DOWN or key == curses.KEY_NPAGE:
            scroll = min(last, position + (1 if key in DOWN else page))
        if key in (curses.KEY_HOME, curses.KEY_END):
            scroll = 0 if key == curses.KEY_HOME else last


def edit_text(window, label, initial, *, hints=()):
    text = initial
    while True:
        visible = begin(window, 'Esc back')
        if visible:
            height, width = window.getmaxyx()
            draw(window, 0, 1, label, ACCENT)
            for i, hint in enumerate(hints, 2):
                draw(window, i, 1, hint, MUTED)
            first = len(hints) + 3 if hints else 2
            for i, row in enumerate(wrap(text + '_', width - 3)[-(height - first - 3):], first):
                draw(window, i, 1, row)
            draw(window, height - 1, 1, 'Enter accept   Ctrl-U clear   Esc back', MUTED)
        window.refresh()
        try:
            key = window.get_wch()
        except curses.error:
            continue
        if key == '\x1b':
            return initial
        if not visible or key == curses.KEY_RESIZE:
            continue
        if key in ('\r', '\n', curses.KEY_ENTER):
            return text
        if key in ('\b', '\x7f', curses.KEY_BACKSPACE):
            text = text[:-1]
        elif key == '\x15':
            text = ''
        elif isinstance(key, str) and key.isprintable() and len(text) < 8192:
            text += key


def json_text(data):
    return json.dumps(data, ensure_ascii=False, indent=2, default=str)


def device_label(device):
    return 'CPU' if device.uuid == 'cpu' else f'GPU {device.index}'


def gib(number):
    return '—' if number is None else f'{number / 1024:.1f}'


def mem(amount):
    if amount is None:
        return '—'
    return f'{amount:.0f} MiB' if 0 < amount < 1024 else f'{amount / 1024:.1f} GiB'


def resource_lines(groups, height):
    """The device itself is the drop target. A running model is a separate selectable row."""
    lines = []
    for group in groups:
        device = group['device']
        lines.extend([('title', group, None), ('bar', group, None)])
        if group['other'] or group['errors']:
            lines.append(('other', group, None))
        for assignment in group['assignments']:
            lines.append(('model', group, assignment))
        if device.vendor in ('cpu', 'nvidia'):
            lines.append(('place', group, None))
        else:
            lines.append(('unsupported', group, None))
        lines.append(('gap', group, None))
    if lines:
        lines.pop()
    if len(lines) > height:
        lines = [row for row in lines if row[0] != 'gap']
    return lines


def row_id(entry):
    kind, group, assignment = entry
    if kind in ('place', 'unsupported'):
        return group['device'].uuid, ''
    if kind == 'model' and assignment['resident']:
        return group['device'].uuid, assignment['record']['unit']
    return None


def meter(window, row, left, width, group):
    total, used = group['capacity'], group['used']
    if not total or used is None:
        draw(window, row, left, 'Memory counters unavailable', MUTED)
        return
    filled = max(0, min(width, round(width * used / total)))
    managed = min(filled, round(width * group['managed'] / total))
    plain = SYMBOLS['cursor'] == '>'
    draw(window, row, left, ('.' if plain else '─') * width, EDGE)
    draw(window, row, left, ('=' if plain else '━') * filled, MUTED)
    draw(window, row, left, ('=' if plain else '━') * managed, ACCENT)


def draw_resources(window, lines, position, top, page, scroll):
    width = window.getmaxyx()[1]
    left = 4 if width >= 68 else 2
    right = width - left
    index = next((i for i, entry in enumerate(lines) if row_id(entry) == position), 0)
    first = next((i for i, entry in enumerate(lines) if entry[1] is lines[index][1]), 0) if lines else 0
    scroll = max(0, min(max(scroll, index - page + 1), max(0, len(lines) - page), index))
    if scroll > first and index - first < page:
        scroll = first
    for row, (kind, group, assignment) in enumerate(lines[scroll:scroll + page], top):
        device = group['device']
        host = device.uuid == 'cpu'
        focused = row_id((kind, group, assignment)) == position
        if kind == 'gap':
            continue
        if kind == 'bar':
            meter(window, row, left, right - left, group)
            continue
        if kind == 'title':
            title = device_label(device)
            color = ACCENT if device.uuid == position[0] else EMPHASIS
            draw(window, row, left, title, color)
            usage = f'{gib(group["used"])} / {gib(group["capacity"])} GiB'
            if host:
                usage = 'RAM   ' + usage
            draw(window, row, right - len(usage), usage, SOFT)
            end = right - len(usage) - 2
            load = value(group['load'], '%')
            if host:
                name = load
            else:
                name = device.label.removeprefix('GeForce ')
                if width >= 68:
                    extra = f'{load:>4}   {value(device.temperature, "°"):>3}   {value(device.draw, " W"):>5}'
                    end -= len(extra) + 2
                    draw(window, row, end + 1, extra, MUTED)
            draw(window, row, left + 8, fit(name, end - left - 8), TEXT)
            continue
        color = SELECT if focused else SOFT
        if focused and kind != 'place':
            draw(window, row, left - 2, SYMBOLS['cursor'], FOCUS)
        if kind == 'model':
            rec = assignment['record']
            label = rec.get('display_name', rec['label'])
            state = state_label(rec)
            if rec.get('owner'):
                state = 'benchmark'
            if not assignment['resident']:
                state = 'split' if assignment.get('split') else 'offload'
            amount = mem(assignment['mib'])
            if assignment['partial']:
                amount = '~' + amount
            slot = right - 29
            if width >= 68:
                draw(window, row, slot, fit(state, 14), color if focused else MUTED)
                if width >= 95 and assignment['resident'] and rec.get('port'):
                    slot -= 12
                    draw(window, row, slot, f':{rec["port"]}', MUTED)
            else:
                slot = right - len(amount)
                if state != 'ready':
                    label = f'{state} · {label}'
            if assignment['resident']:
                draw(window, row, left, SYMBOLS['active'], color)
            else:
                draw(window, row, left, '+' if SYMBOLS['cursor'] == '>' else '↳', MUTED)
            draw(window, row, left + 3, fit(label, slot - left - 4), color)
        elif kind == 'other':
            color = MUTED
            text = 'System & other apps' if host else 'Other processes & driver'
            if group['errors']:
                text = 'Partial data · I for details'
            amount = mem(group['other'])
            draw(window, row, left + 3, fit(text, right - left - len(amount) - 5), MUTED)
        else:
            color = FOCUS if focused else MUTED
            amount = mem(group['free']) + ' free'
            text = '+  Add model' if kind == 'place' else 'Detection only'
            draw(window, row, left, text, color)
        draw(window, row, right - len(amount), amount, color)
    return scroll


def usage_details(group, stats):
    device = group['device']
    host = device.uuid == 'cpu'
    lines = [device.label, f'Used   {mem(group["used"])}    Free   {mem(group["free"])}',
             f'Models   {mem(group["managed"])}    Other   {mem(group["other"])}']
    if host:
        ram = stats.get('ram', {})
        lines += [f'Swap free   {mem(ram.get("swap_free"))} / {mem(ram.get("swap_total"))}',
                  'Other includes GPU worker overhead. Process sizes use PSS.']
    else:
        lines += [device.uuid, f'Driver   {device.driver or "—"}    CUDA   {device.cuda or "—"}    CC   {device.cc or "—"}',
                  f'Limit   {value(device.limit, " W")}    Unattributed   {mem(group["unattributed"])}']
    for entry in group['assignments']:
        if not entry['resident']:
            basis = ' · worker PSS estimate' if host and entry['partial'] else ''
            tag = 'split' if entry.get('split') else 'offload'
            lines.append(f'{entry["record"]["label"]} · {tag} · {entry["source"]}{basis}')
    lines.extend(group['errors'])
    lines.extend(['', 'PID      Process                RAM PSS     Swap PSS' if host
                  else 'PID      Process                VRAM        Mode'])
    for task in group['processes']:
        name = fit(task['name'], 20)
        amount = mem(task.get('pss' if host else 'mib'))
        extra = mem(task.get('swap')) if host else task.get('kind', '')
        owner = task.get('unit') or 'external'
        lines.append(f'{task["pid"]:<8} {name:<21}  {amount:<10}  {extra}   {owner}')
    return '\n'.join(lines)


def summary(window, top, groups, device):
    """The compact list uses the same counters as Resources."""
    height, width = window.getmaxyx()
    compact = width < 68
    left = 2 if compact else 4
    cards = [group for group in groups if group['device'].uuid != 'cpu']
    host = [group for group in groups if group['device'].uuid == 'cpu']
    limit = max(2, height // 4 - 1)
    if len(cards) > limit:
        selected = next((i for i, g in enumerate(cards) if g['device'].uuid == device.uuid), 0)
        start = min(max(0, selected - limit // 2), len(cards) - limit)
        cards = cards[start:start + limit]
    for row, group in enumerate(cards + host, top):
        card = group['device']
        cpu = card.uuid == 'cpu'
        focused = card.uuid == device.uuid
        used, total = group['used'], group['capacity']
        title = 'RAM' if cpu else device_label(card)
        if focused:
            draw(window, row, left - 2, SYMBOLS['cursor'], ACCENT)
        draw(window, row, left, title, ACCENT if focused else SOFT)
        amount = f'{gib(used):>4} / {gib(total):>4}' + ('G' if compact else ' GiB')
        tail = ('CPU ' if cpu else '') + value(group['load'], '%')
        end = width - left
        if width >= 88:
            if not cpu:
                draw(window, row, end - 7, f'{value(card.draw, " W"):>7}', MUTED)
                draw(window, row, end - 16, f'{value(card.temperature, "°"):>4}', MUTED)
            end -= 22
        draw(window, row, end - cells(tail), tail, SOFT)
        offset = end - (10 if compact else 13) - cells(amount)
        draw(window, row, offset, amount, SOFT)
        if not cpu:
            name = card.label.removeprefix('GeForce ')
            length = min(10 if compact else 16, offset - left - 8)
            draw(window, row, left + 7, fit(name, length), TEXT if focused else SOFT)
        start = left + (19 if compact else 25)
        length = offset - start - 3
        if length >= 4 and total and used is not None:
            fill = max(0, min(length, round(length * used / total)))
            bar = '━' if SYMBOLS['cursor'] == '›' else '-'
            draw(window, row, start, bar * length, TRACK)
            draw(window, row, start, bar * fill, ACCENT if focused else MUTED)
    return top + len(cards) + len(host)


def columns(headers, rows, available, pan):
    # Rotate complete columns, preserving names and offering full values via I.
    order = [0] + [1 + (n + pan) % (len(headers) - 1) for n in range(len(headers) - 1)]
    maxima = [max(cells(clean(row[i])) for row in [headers, *rows]) for i in range(len(headers))]
    sizes = {0: min(maxima[0], max(18, available // 2))}
    for i in order[1:]:
        space = available - sum(sizes.values()) - 3 * len(sizes)
        if maxima[i] <= space:
            sizes[i] = maxima[i]
        elif len(sizes) == 1 and pan:
            sizes[i] = max(1, space)
            break
    sizes[0] += min(maxima[0] - sizes[0], available - sum(sizes.values()) - 3 * (len(sizes) - 1))
    return sizes


def on_disk(item):
    footprint = item.get('footprint', {})
    size = footprint.get('bytes')
    if size is None:
        return '?' if footprint.get('partial') else '—'
    return ('~' if footprint.get('partial') else '') + disk_size(size)


def read_storage(components, measure):
    # Reuse component sizes between scans. File systems can fill up independently.
    sizes = storage.footprints(components) if measure else [item['footprint'] for item in components]
    paths = [item.get('mount') or item['path'] for item in sizes if item.get('path')]
    return components, sizes, storage.volumes(paths)


def disk_summary(window, top, disks, selected):
    height, width = window.getmaxyx()
    compact = width < 68
    left = 2 if compact else 4
    if not disks:
        title = 'Reading disks…' if disks is None else 'Disk usage unavailable'
        draw(window, top, left, title, MUTED)
        return top + 1
    limit = max(2, min(5, height // 7))
    focus = next((i for i, d in enumerate(disks) if d['path'] == selected), 0)
    start = min(max(0, focus - limit + 1), max(0, len(disks) - limit))
    shown = disks[start:start + limit]
    end = width - left
    meter_x = left + (12 if compact else min(25, width // 4))
    amount_end = end - (6 if compact else 24)
    meter_end = amount_end - (16 if compact else 23)
    for row, disk in enumerate(shown, top):
        path = disk['path']
        used, total, free = disk['used'], disk['total'], disk['free']
        current = path == selected
        if current:
            draw(window, row, left - 2, SYMBOLS['cursor'], ACCENT)
        draw(window, row, left, fit(path, meter_x - left - 2), ACCENT if current else SOFT)
        if not total or used is None:
            draw(window, row, meter_x, 'Usage unavailable', MUTED)
            continue
        fraction = min(1, max(0, used / total))
        if not compact:
            remaining = disk_size(free) + ' free'
            draw(window, row, end - len(remaining), remaining, MUTED)
        percent = f'{fraction:.0%}'
        draw(window, row, end - (0 if compact else 17) - len(percent), percent, SOFT)
        unit, factor = ('TiB', 2**40) if total >= 2**40 else ('GiB', 2**30)
        precision = 0 if compact and unit == 'GiB' else 1
        amount = f'{used / factor:.{precision}f} / {total / factor:.{precision}f} {unit}'
        draw(window, row, amount_end - len(amount), amount, SOFT)
        length = min(meter_end, amount_end - len(amount) - 2) - meter_x
        if length >= 3:
            bar = '━' if SYMBOLS['cursor'] == '›' else '-'
            draw(window, row, meter_x, bar * length, TRACK)
            draw(window, row, meter_x, bar * round(length * fraction), ACCENT if current else MUTED)
    return top + len(shown)


def package_section(kind):
    return {'Engine': 'Engines', 'Dependencies': 'Runtimes & libraries'}.get(kind, kind)


def search_line(window, row, query, device, hint='Name or ID'):
    width = window.getmaxyx()[1]
    left = 4 if width >= 68 else 2
    target = device_label(device)
    space = width - 2 * left - len(target) - 11
    start = max(0, cells(query) - space)
    draw(window, row, left, 'Search', ACCENT)
    draw(window, row, left + 8, crop(query, space, start) + '_', TEXT)
    if not query:
        draw(window, row, left + 10, fit(hint, space - 2), MUTED)
    draw(window, row, width - left - len(target), target, MUTED)


def table(window, top, page, headers, rows, cursor, scroll, pan, active, sections=()):
    width = window.getmaxyx()[1]
    library_view = headers[0] == 'Recipe'
    margin = 2 if width >= 68 else 0
    x0 = margin + 2
    available = width - x0 - max(2, 2 * margin)
    layout = columns(headers, rows, available, pan)
    if (library_view or sections) and not pan and len(headers) >= 4:
        layout = {i: n for i, n in layout.items() if i < 4}
        if 3 not in layout:
            # Keep the device or on-disk size visible even on narrow terminals.
            last = max(cells(row[3]) for row in [headers, *rows])
            if last + 20 <= available:
                layout = {0: min(layout[0], available - last - 3)}
                second = max(cells(row[1]) for row in [headers, *rows])
                if second + last + 23 <= available:
                    layout = {0: min(layout[0], available - second - last - 6), 1: second}
                layout[3] = last
    extra = max(0, available - sum(layout.values()) - 3 * (len(layout) - 1))
    gap = 3 + extra // max(1, len(layout) - 1)
    groups = sections or ([r[4] for r in rows] if library_view else [])
    breaks = {i for i in range(1, len(groups)) if groups[i] != groups[i - 1]}
    if library_view and len(rows) + len(breaks) > page:
        breaks.clear()
    # Cursor and scroll count selectable items. A section change takes one extra
    # screen row, with the top section always sharing the column header.
    separation = 2 if sections and len(rows) + 2 * len(breaks) <= page else 1
    offsets = []
    added = 0
    for i in range(len(rows)):
        if i in breaks:
            added += separation
        offsets.append(i + added)
    scroll = min(cursor, scroll)
    if rows:
        while scroll and offsets[-1] - offsets[scroll - 1] < page:
            scroll -= 1
        while offsets[cursor] - offsets[scroll] >= page:
            scroll += 1
    if sections:
        headers = (sections[scroll], *headers[1:])
    row = top
    for n, data in enumerate([headers, *rows[scroll:scroll + page]]):
        index = scroll + n - 1
        if n:
            row = top + 1 + offsets[index] - offsets[scroll]
            if row > top + page:
                break
            if sections and index != scroll and index in breaks:
                draw(window, row - 1, x0, sections[index], MUTED)
        focused = n and index == cursor
        if focused:
            draw(window, row, margin, ' ' * (width - 2 * margin - 1), ROW)
            draw(window, row, margin, '▎' if SYMBOLS['cursor'] == '›' else '>', ROW_FOCUS)
        if n and index in active and not (library_view and 3 in layout):
            draw(window, row, margin, SYMBOLS['active'], ROW_FOCUS if focused else TEXT)
        x = x0
        for i, size in layout.items():
            color = MUTED if not n else ROW if focused else TEXT if i == 0 else SOFT
            if library_view and i == 3 and n and data[i]:
                color = ROW_FOCUS if focused else TEXT
            text = fit(data[i], size)
            if sections and i == 3:
                text = text.rjust(size)
            if i == list(layout)[-1] and len(layout) > 1:
                x = x0 + available - size
            draw(window, row, x, text, color)
            x += size + gap
    return scroll


def background(function):
    # A slow driver poll must neither consume keystrokes nor hold the terminal open on exit.
    future = Future()

    def poll():
        try:
            future.set_result(function())
        except Exception as exc:
            future.set_exception(exc)

    threading.Thread(target=poll, daemon=True).start()
    return future


def poll_resources():
    devices, error, records = current(health=True)
    stats = resources.overview(devices, list(records.values()))
    if not any(d.uuid == 'cpu' for d in devices):
        devices.append(gpu.cpu())
    return devices, error, records, stats


def preview(window, title, function):
    future = background(function)
    # Let fast local reads finish before drawing a transient progress screen.
    try:
        return future.result(timeout=.015)
    except TimeoutError:
        pass
    while not future.done():
        if dialog(window, title, [line('Loading…', color=BUSY)], [('esc', 'back')]) == ESC:
            return None
    return future.result()


def preset_target(item, targets):
    label = targets.get(item['device'], item.get('device_label', item['device']))
    if pair := item.get('split'):
        label += f' + {targets.get(pair[0], pair[0])} · {100 - pair[1]}/{pair[1]}'
    return label


def preset_contents(row, targets):
    lines = []
    for item in row['models']:
        target = preset_target(item, targets)
        lines.append(f'{target}   {item["label"]}')
        if item.get('options'):
            lines.append('    ' + '   '.join(f'{k}={v}' for k, v in item['options'].items()))
    return lines


def save_preset(window, rows, targets, current=None):
    name = current['name'] if current else edit_text(window, 'Preset name', '').strip()
    if not name:
        return
    if not current:
        key = normalize('NFC', name.casefold())
        current = next((r for r in rows if normalize('NFC', r['name'].casefold()) == key), None)
    snapshot = preview(window, 'Running models', partial(layouts.capture, name))
    if not snapshot:
        return
    lines = [name, '']
    if current:
        lines.extend(['Previously saved', *preset_contents(current, targets), ''])
    lines.extend(['Running models', *preset_contents(snapshot, targets)])
    title = 'Update preset' if current else 'Save preset'
    if viewer(window, title, '\n'.join(lines), approve='overwrite' if current else 'save'):
        def save():
            layouts.save(snapshot, expected=current)
            return f'Preset saved · {name}'
        return save


def apply_preset(window, row):
    plan = preview(window, 'Review preset', partial(layouts.plan, row['name']))
    if not plan:
        return
    if plan['revision'] != row['revision']:
        raise ShooError('This preset changed. Reopen Presets to review it.')
    lines = [row['name'], '']
    changes = False
    interrupts = False
    for step in plan['actions']:
        action = step['action']
        changes |= action in ('start', 'replace', 'stop')
        interrupts |= action in ('replace', 'stop')
        label = step['label']
        if action == 'replace':
            label = f'{step["previous"]} → {label}'
        lines.append(f'{action.title():<10}{step["device"]}   {label}')
        if step.get('options') and action in ('start', 'replace'):
            lines.append('          ' + '   '.join(f'{k}={v}' for k, v in step['options'].items()))
        if step.get('unit') and action in ('replace', 'stop'):
            lines.append('          ' + step['unit'])
    if interrupts:
        lines.extend(['', 'Stopping or replacing a model interrupts its requests.'])
    if not changes:
        viewer(window, 'Review preset', '\n'.join([*lines, '', 'No changes to apply.']))
        return
    codes = []
    approve = 'review code' if plan['approvals'] else 'apply'
    if not viewer(window, 'Review preset', '\n'.join(lines), approve=approve):
        return
    if plan['approvals']:
        trust = ['Run model Python in bubblewrap for this launch only.',
                 'Selected GPU only. Read-only weights and runtime.',
                 'No external network or user credentials. Six-hour limit.']
        for item in plan['approvals']:
            trust.extend(['', f'{item["label"]}   {item["device"]}', item['digest']])
            codes.append(item['digest'])
        if not viewer(window, 'Third-party code', '\n'.join(trust), approve='trust and apply', approve_key='t'):
            return
    return partial(layouts.apply, row['name'], expected=plan['fingerprint'], trust_codes=codes)


def preset_menu(window, devices):
    rows = preview(window, 'Presets', layouts.items)
    if rows is None:
        return
    targets = {d.uuid: device_label(d) for d in devices}
    cursor = 0
    while True:
        lines = []
        for i, row in enumerate(rows):
            count = len(row['models'])
            lines.append(line(row['name'], f'{count} model' + ('s' if count != 1 else ''),
                              side=MUTED, mark=cursor == i))
            if cursor == i:
                for item in row['models']:
                    label = preset_target(item, targets)
                    lines.append(line('   ' + item['label'], label, SOFT, MUTED))
                lines.append(line())
        lines.append(line('+  Save current models', color=ACCENT, mark=cursor == len(rows)))
        selected = rows[cursor] if cursor < len(rows) else None
        hints = [('↑↓', 'select'), ('Enter', 'review'), ('S', 'save current'),
                 ('U', 'update'), ('D', 'delete')] if selected else [('Enter', 'save current')]
        key = dialog(window, 'Presets', lines, [*hints, ('Esc', 'back')])
        if key == ESC:
            return
        if key in UP + DOWN:
            cursor = (cursor + (1 if key in DOWN else -1)) % (len(rows) + 1)
        elif key == ord('s') or (key in ENTER and not selected):
            if task := save_preset(window, rows, targets):
                return task
        elif selected and key == ord('u'):
            if task := save_preset(window, rows, targets, selected):
                return task
        elif selected and key == ord('d'):
            lines = [selected['name'], '', *preset_contents(selected, targets), '', 'Running models stay active.']
            if viewer(window, 'Delete preset', '\n'.join(lines), approve='delete'):
                return partial(layouts.remove, selected['name'], expected=selected)
        elif selected and key in ENTER:
            if task := apply_preset(window, selected):
                return task


def select_profile(window, model, device):
    profiles = model_settings.profiles(model, device)
    labels = [p['label'] + (' · Recommended' if p.get('recommended') else '') for p in profiles]
    n = choose(window, 'Profile', [line(model.label, device_label(device), SOFT), line()], labels)
    if n is not None:
        return profiles[n]['options'].copy()


def review_recipe(window, entry, device, *, requested='', storage='', launch=False, replace=''):
    op = preview(window, 'Resolve dependencies', partial(recipes.plan, entry, device, requested=requested,
                                                      storage=storage, launch=launch, replace=replace))
    if not op:
        return
    verb = 'start' if launch and op.get('saved_revision') and not op['bytes'] else 'install & start' if launch else 'install'
    approval = ('trust & ' if op['trust'] else '') + verb
    files = '\n\n'.join(f'{step["url"]}\n{step["sha256"]}' for step in op['sources'])
    if viewer(window, 'Review recipe', op['review'], approve=approval, files=files):
        if op.get('code_approval'):
            code = [op['recipe'], op['version'], device_label(device), '', *op['model_code'], '',
                    'Isolated Python · selected GPU · no external network', op['code_approval']]
            if not viewer(window, 'Model Python', '\n'.join(code), approve='trust once'):
                return
        return partial(recipes.execute, op, op['fingerprint'], trust_code=op.get('code_approval', ''))


def recipe_components(window, name, plan):
    if plan.get('dependency_error'):
        raise ShooError(plan['dependency_error'])
    heading = 'Review recipe'
    size = mem(plan['bytes'] / 2**20)
    text = [name]
    if plan['label'] != name:
        text.append(plan['label'])
    text.extend(['', f'Download       {size}'])
    if plan.get('storage'):
        text.append(f'Storage        {plan["storage"]}')
    if plan.get('device'):
        text.append(f'Target         {plan.get("device_label", plan["device"])}')
    for dep in plan.get('dependencies', []):
        status = 'Reuse' if dep['reused'] else 'Install'
        prefix = dep['provider'] + '/' if dep.get('provider') else ''
        text.append(f'{status:<15}{prefix}{dep["id"]}  {dep["version"]}')
    origins, files = [], []
    for source in plan['sources']:
        url = urlsplit(source['url'])
        origin = url.netloc + '/' + '/'.join(url.path.strip('/').split('/')[:2])
        if origin not in origins:
            origins.append(origin)
        files.extend([source['url'], source['sha256'], ''])
    text.extend(['', *origins, '', plan['permissions']])
    if plan['trust']:
        code = ', '.join(f'{k} {v}' for k, v in plan['code'].items())
        text += ['', f'Trust this code version   {code}', plan['trust']]
    approve = 'trust & save recipe' if plan['trust'] else 'save recipe'
    if viewer(window, heading, '\n'.join(text), approve=approve, files='\n'.join(files)):
        return partial(selection.install, plan)


def split_action(window, item, device, devices, records):
    model, options = item['model'], item['options']
    if model.engine != 'llama.cpp' or device.vendor != 'nvidia':
        raise ShooError('Select a llama.cpp recipe on an NVIDIA GPU.')
    others = [d for d in devices if d.uuid != device.uuid and d.vendor == 'nvidia']
    if not others:
        raise ShooError('A second NVIDIA GPU is required.')
    n = choose(window, 'Second GPU', [line(item['label'], device_label(device)), line()],
               [f'{device_label(d)}   {d.label}' for d in others])
    if n is None:
        return
    other = others[n]
    value = edit_text(window, f'{device_label(other)} · target share of GPU layers (%)', '',
                      hints=('Enter a number from 1 to 99.',)).strip()
    if not value:
        return
    placement = split.parse(f'{other.uuid}:{value}', devices)
    split.check(model, device, placement, options, records)
    percent = placement[1]
    lines = [item['label'], '', f'{device_label(device)}   {device.label}   {100 - percent}%',
             f'{device_label(other)}   {other.label}   {percent}%', '',
             'One instance. Stop from the first GPU.', 'Layer targets are approximate. VRAM use varies.']
    if not viewer(window, 'Split layers', '\n'.join(lines), approve='start'):
        return

    def start():
        if preset := item['preset']:
            presets.resolve(preset, [device], target=device.uuid)
        return runtime.start(model, device, options=options, split=placement,
                             preset_name=preset['name'] if preset else '')

    return start


def place(window, item, device, records):
    model, options, preset = item['model'], item['options'], item['preset']
    selection.check(model, device, options)
    live = runtime.on_device(records, device, live=True)
    replace = None
    alongside = False
    if any(r.get('split') for r in live):
        raise ShooError('Stop the split instance on its primary GPU first.')
    if any(r.get('owner') for r in live):
        raise ShooError('A benchmark owns this device.')
    existing = next((r for r in live if runtime.reusable(r, model, options)), None)
    if live and not existing:
        if len(live) == 1 and live[0]['model'] == model.id:
            if not confirm_replace(window, live[0], model, device):
                return
            replace = live[0]['unit']
        else:
            names = [f'Replace {r["label"]}' for r in live]
            answer = choose(window, 'Place model', [line(selection.label(model), device.label), line()],
                            ['Cancel', 'Add alongside running models', *names])
            if not answer:
                return
            if answer == 1:
                alongside = True
            else:
                old = live[answer - 2]
                if not confirm_replace(window, old, model, device):
                    return
                replace = old['unit']
    digest = isolation.fingerprint(model, device)
    if digest:
        revision = model.settings.get('package', {}).get('revision', model.source.name)
        content = (f'{model.label}\n{revision}\n{device.label} · {device.uuid}\n{digest}\n'
                   'Run Python from the model in bubblewrap. Selected GPU only. Read-only weights and runtime. '
                   'No external network or user credentials. Six-hour limit.')
        if not viewer(window, 'Third-party code', content, approve='trust and run'):
            return

    def start():
        current = model
        if preset:
            current, _, _ = presets.resolve(preset, [device], target=device.uuid)
        return runtime.start(current, device, replace=replace, options=options, trust_code=digest,
                             preset_name=preset['name'] if preset else '', alongside=alongside)

    return start


def manage(window, item, key):
    name = item['id']
    if not item.get('installed'):
        raise ShooError('No managed installation for this entry.')
    rollback = key == ord('z')
    title = 'Roll back' if rollback else 'Remove'
    if viewer(window, title, f'{item["label"]} · {item["installed"]}', approve='confirm'):
        return partial(packages.rollback if rollback else packages.remove, name)


def select_storage(window, current, title='Weights disk'):
    volumes = preview(window, 'Storage', packages.volumes)
    if volumes is None:
        return
    default = str(packages.store.DATA)
    paths = [item['path'] for item in volumes]
    names = [f'{disk_size(item["free"]):>10} free   ' + ('Default' if item['path'] == default else item['path'])
             for item in volumes]
    cursor = paths.index(current) if current in paths else 0
    n = choose(window, title, [line('Current', current or 'Default', MUTED), line()],
               [*names, 'Choose a directory…'], cursor)
    if n is not None:
        return paths[n] if n < len(paths) else edit_text(window, 'Existing storage directory', '').strip()


def move_package(window, item):
    old = item['package'].get('installed_storage')
    if not old:
        raise ShooError('The storage location is unavailable.')
    destination = select_storage(window, old, 'Move package to')
    if not destination or destination == old:
        return
    plan = preview(window, 'Check storage', partial(packages.move_plan, item['id'], destination))
    if not plan:
        return
    text = '\n'.join([plan['label'], '', 'From   ' + plan['installed_storage'], 'To     ' + plan['storage'],
                      '', disk_size(plan['bytes']) + ' including rollback versions',
                      'Shoo checks each copy before removing the original. Recipes stay linked.'])
    if viewer(window, 'Move package', text, approve='move'):
        return partial(packages.move, item['id'], destination, expected=plan['fingerprint'])


def compose(window, component, devices, target, saved=None, initial=None, selected=None, storage=''):
    """Edit a draft locally. No installation, settings write or launch on selection."""
    available = {}
    issues = {}
    for device in devices:
        try:
            available[device.uuid] = library.choices(component, device)
        except ShooError as exc:
            issues[device.uuid] = str(exc)
    if not available:
        raise ShooError(issues.get(target.uuid, 'No compatible device.'))
    if target.uuid not in available:
        compatible = [d for d in devices if d.uuid in available]
        pick = choose(window, 'Choose a compatible device', [line(issues[target.uuid], color=BUSY), line()],
                      [device_label(d) + '   ' + d.label for d in compatible])
        if pick is None:
            return
        target = compatible[pick]
    variants = available[target.uuid]
    model = selected if selected in variants else variants[0]
    name = saved['name'] if saved else component['label'].replace('/', ' ').replace('\\', ' ')[:64].strip()
    package = component.get('package') or {}
    fixed = component['local'] or package.get('installed_storage')
    storage = storage or package.get('installed_storage', '')
    options = saved['options'].copy() if saved else selection.options(model, target)
    if initial is not None:
        options = initial
    draft = name, model, target, options, storage
    last = None
    cursor = 0
    error = ''
    while True:
        info = model.settings.get('package', {})
        artifact, engine = library.component_id(model)
        if last != (model, target):
            last = model, target
            profiles = model_settings.profiles(model, target)
            kind = library.category(model)
        profile = next((p['label'] for p in profiles if p['options'] == options), 'Custom')
        location = str(model.source) if component['local'] else storage or 'Default'
        label = 'Review recipe' if info.get('preview') else 'Save recipe'
        fields = [('Name', name), ('Weights', ' · '.join(model.quant) or artifact),
                  ('Engine', engine + '  ' + info.get('engine_version', '')),
                  ('Run on', device_label(target) + (' · ' + target.label if target.vendor != 'cpu' else '')),
                  ('Storage', location), ('Profile', profile)]
        lines = [line(component['label'], kind, SOFT), line()]
        lines += [line(k, v, mark=i == cursor) for i, (k, v) in enumerate(fields)]
        lines += [line(), line(label, color=ACCENT, mark=cursor == len(fields))]
        if error:
            lines += [line(), line(error, color=ERROR)]
        hints = (('↑↓', 'select'), ('Enter', 'choose'), ('S', 'save'), ('I', 'details'), ('Esc', 'back'))
        key = dialog(window, 'Edit recipe' if saved else 'Build recipe', lines, hints)
        if key == ESC:
            if draft != (name, model, target, options, storage):
                if choose(window, 'Unsaved changes', [], ('Keep editing', 'Discard changes')) != 1:
                    continue
            return
        if key in UP + DOWN:
            cursor = (cursor + (1 if key in DOWN else -1)) % (len(fields) + 1)
            continue
        if key == ord('i'):
            viewer(window, 'Components', '\n'.join([name, model.id, engine, location, target.uuid, '',
                                                    json_text(options)]))
            continue
        if key not in ENTER and key != ord('s'):
            continue
        error = ''
        try:
            if key == ord('s') or cursor == len(fields):
                presets.validate_name(name, expected=saved)
                selection.check(model, target, options)
                install = None
                if info.get('preview'):
                    plan = library.install_plan(model, target, storage)
                    install = recipe_components(window, name, plan)
                    if not install:
                        continue
                return partial(library.assemble, name, model, target, options, install, saved)
            if cursor == 0:
                name = edit_text(window, 'Recipe name', name).strip()
            elif cursor in (1, 2):
                pool = variants if cursor == 1 else [m for m in variants if library.component_id(m)[0] == artifact]
                by_key = {}
                for candidate in pool:
                    by_key.setdefault(library.component_id(candidate)[cursor - 1], candidate)
                values = list(by_key)
                labels = []
                for key_id, candidate in by_key.items():
                    build = candidate.settings.get('package', {})
                    desc = ' '.join(candidate.quant) if cursor == 1 else build.get('engine_version', '')
                    labels.append(f'{key_id}   {desc}')
                n = choose(window, fields[cursor][0], [], labels, values.index((artifact, engine)[cursor - 1]))
                if n is not None:
                    chosen = next((m for m in pool if library.component_id(m) == (values[n], engine)),
                                  by_key[values[n]]) if cursor == 1 else by_key[values[n]]
                    if chosen != model:
                        model, options = chosen, selection.options(chosen, target)
            elif cursor == 3:
                labels = [f'{device_label(d)}   {d.label}' + (' · unavailable' if d.uuid in issues else '')
                          for d in devices]
                n = choose(window, 'Run on', [], labels, devices.index(target))
                if n is not None and devices[n] != target:
                    if devices[n].uuid in issues:
                        raise ShooError(issues[devices[n].uuid])
                    target = devices[n]
                    variants = available[target.uuid]
                    model = next((m for m in variants if library.component_id(m)[0] == artifact), variants[0])
                    options = selection.options(model, target)
            elif cursor == 4:
                if fixed:
                    viewer(window, 'Storage', location + ('\n\nLocal files stay under your control.' if component['local']
                                                        else '\n\nUse M in Dependencies to move all managed weights.'))
                else:
                    storage = select_storage(window, storage) or storage
            elif cursor == 5:
                selected = select_profile(window, model, target)
                if selected is not None:
                    options = selected
        except FAILURES as exc:
            error = str(exc)


def toggle_case(cases, model, options):
    case = dict(model=model.id, options=options)
    if case in cases:
        cases.remove(case)
    else:
        cases.append(case)
    return f'Benchmark cases · {len(cases)}'


def approve_plan(window, plan, job=None):
    text = [f'{plan["gpu"]} · {plan["count"]} trials · up to {plan["seconds"] / 60:.1f} min',
            f'Repeats {plan["repeats"]}, workloads {len(plan["workloads"])}',
            *[f'{case.get("label", case["model"])} · {case["options"]}' for case in plan['cases']]]
    if plan.get('download_bytes'):
        text.append(f'Download   {plan["download_bytes"] / 2**20:.1f} MiB including shared dependencies')
    if plan.get('until'):
        text.append(f'Finish by {plan["until"]}')
    if plan.get('conflicts'):
        text.append('Busy · existing workloads will keep running')
        text.extend(plan['conflicts'])
    text.extend(plan['approvals'])
    text.append('Plan · ' + plan['id'])
    if not viewer(window, 'Resume' if job else 'Benchmark plan', '\n'.join(text), approve='continue'):
        return None
    kwargs = {}
    for key, title, arg in [('installs', 'Install and trust these versions', 'install_consent'),
                            ('code', 'Isolated model code', 'code_consent'),
                            ('watts', 'Temporary GPU power limit', 'power_consent')]:
        if not plan.get(key):
            continue
        description = [plan['gpu'], json_text(plan[key]), *plan['approvals'], plan['id']]
        if key == 'watts':
            description.insert(1, 'Original and range, W · ' + json_text(plan['power_limits']))
        if not viewer(window, title, '\n'.join(description), approve='approve this plan'):
            return None
        kwargs[arg] = plan['id']
    return partial(bench.resume, job, **kwargs) if job else partial(bench.submit, plan, **kwargs)


def configure_bench(window, cases, device, draft):
    if not cases:
        raise ShooError('Use Space in Recipes to add a model.')
    labels = [('repeats', 'Repeats'), ('budget', 'Time budget, s (0 unlimited)'), ('until', 'Finish by HH:MM'),
              ('matrix', 'Settings matrix'), ('workloads', 'Workloads'), ('warmup', 'Warmup runs'),
              ('stabilize', 'Thermal warmup, s'), ('timeout', 'Trial timeout, s'), ('wait', 'Wait for device, s'),
              ('max_temp', 'Temperature limit, °C'), ('max_load', 'Background load, %'), ('watts', 'Power limits, W')]
    cursor = 0
    while True:
        rows = [line('Review and run', f'{len(cases)} selected', ACCENT if not cursor else TEXT, mark=not cursor)]
        for n, (key, label) in enumerate(labels, 1):
            text = draft[key] if key == 'until' else json.dumps(draft[key], ensure_ascii=False)
            if key == 'matrix':
                text = ', '.join(draft[key]) if draft[key] else 'current'
            elif key == 'workloads':
                text = 'default' if draft[key] == [{}] else str(len(draft[key]))
            elif key == 'watts':
                text = ', '.join(map(str, draft[key])) if draft[key] else 'unchanged'
            elif text == '0':
                text = '—'
            rows.append(line(label, text or '—', ACCENT if cursor == n else TEXT, SOFT, n == cursor))
        rows.append(line('Edit selection', color=ACCENT if cursor == len(rows) else TEXT, mark=cursor == len(rows)))
        key = dialog(window, 'Overnight benchmark', rows, [('↑↓', 'select'), ('enter', 'open'), ('esc', 'back')], device.label)
        if key == ESC:
            return None
        if key in UP + DOWN:
            cursor = (cursor + (-1 if key in UP else 1)) % len(rows)
        if key not in ENTER:
            continue
        try:
            if not cursor:
                plan = preview(window, 'Checking plan',
                               partial(bench.prepare, dict(draft, gpu=device.uuid, cases=cases.copy())))
                if plan:
                    action = approve_plan(window, plan)
                    if action:
                        return action
            elif cursor == len(rows) - 1:
                selected = choose(window, 'Remove a case', [], [f'{c["model"]} {c["options"]}' for c in cases])
                if selected is not None:
                    cases.pop(selected)
                    if not cases:
                        return None
            else:
                name, label = labels[cursor - 1]
                raw = draft[name] if name == 'until' else json.dumps(draft[name], ensure_ascii=False)
                placeholder = {'matrix': ' · JSON  {"context":[4096,8192]}',
                               'workloads': ' · JSON  [{"prompt":"...","seed":42}]',
                               'watts': ' · watts, comma-separated'}.get(name, '')
                if name == 'watts':
                    raw = ', '.join(map(str, draft[name]))
                edited = edit_text(window, label + placeholder, raw)
                if name == 'watts':
                    parsed = [int(x) for x in edited.split(',') if x.strip()]
                else:
                    parsed = edited if name == 'until' else json.loads(edited)
                if type(parsed) is not type(draft[name]):
                    raise ShooError(f'Invalid value · {label}')
                draft[name] = parsed
        except FAILURES as exc:
            viewer(window, 'Check your plan', str(exc))


def draw_tabs(window, page, count, top):
    width = window.getmaxyx()[1]
    x = inset = 4 if width >= 68 else 2
    gap = 5 if width >= 88 else 3 if width >= 68 else 2 if width >= 54 else 1
    for i, name in enumerate(PAGES):
        if width < 50 and i == BENCHMARKS:
            name = 'Bench'
        draw(window, top, x, name, ACCENT if page == i else MUTED)
        x += cells(name) + gap
    arrow = '▾' if SYMBOLS['cursor'] == '›' else 'v'
    selector = 'F3 Presets ' + arrow if width - inset - x >= 12 else 'F3 ' + arrow
    right = width - inset - cells(selector)
    if right - x >= cells(count) + 3:
        draw(window, top, right - 3 - cells(count), count, MUTED)
    draw(window, top, right, selector, SOFT)


HINTS = [
    [('Enter', 'add model'), ('V', 'presets'), ('I', 'usage'), ('X', 'stop'), ('L', 'logs'), ('P', 'power'),
     ('S', 'settings'), ('B', 'benchmark plan')],
    [('Enter', 'start'), ('F', 'category'), ('A /', 'find and install a recipe'), ('I', 'recipe info'),
     ('S', 'settings or restart service'), ('V', 'profile'), ('G', 'split llama.cpp across two GPUs'),
     ('N', 'copy recipe'), ('E', 'edit recipe'), ('D', 'forget recipe'), ('X', 'stop'), ('L', 'logs'),
     ('Space', 'mark for benchmark'), ('T', 'benchmark profile'), ('B', 'benchmark plan'), ('P', 'power')],
    [('Enter', 'details'), ('F', 'filter'), ('I / F2', 'details'), ('S', 'search dependencies'),
     ('M', 'move'), ('Z', 'roll back'), ('D', 'remove'),
     ('Space', 'mark for benchmark'), ('T', 'benchmark profile'), ('B', 'benchmark plan')],
    [('B', 'new plan'), ('Enter', 'report'), ('X', 'cancel'), ('I', 'details'), ('V', 'resume'), ('S', 'save profile')],
]
COMMON = [('← →', 'device'), ('C', 'CPU'), ('[ ]', 'columns'), ('R', 'refresh'),
          ('F3', 'device presets'), ('F4 / ,', 'theme'), ('Q', 'quit')]


def draw_footer(window, view, note, cases, item, *, searching=False):
    height, width = window.getmaxyx()
    message, color = note
    left = 4 if width >= 68 else 2
    if message:
        draw(window, height - 2, left, fit(message, width - 2 * left), color)
    elif cases:
        draw(window, height - 2, left, f'{len(cases)} selected' + ('' if searching else '   B plan'), SOFT)
    action = HINTS[view][0]
    if view == RESOURCES and item and item[0] == 'model':
        action = 'Enter', 'details'
    if width < 54:
        action = action[0], action[1].split()[0]
    hints = [('Tab', 'switch')]
    if view != PACKAGES and not (view == LIBRARY and (width < 58 or item and 'server' in item)) and (view != RESOURCES or width >= 58):
        hints.append(('←→', 'device'))
    if view == LIBRARY:
        hints.append(('A', 'install'))
    if view == PACKAGES:
        hints.append(('S', 'search'))
    if item or view in (RESOURCES, BENCHMARKS):
        hints.append(action)
    if view == LIBRARY and item:
        hints.append(('I', 'info'))
    if view == PACKAGES and item and item['package'] and item['package'].get('installed'):
        hints.append(('M', 'move'))
    if view == RESOURCES or width >= 68:
        hints.append(HINTS[view][1])
        if view == RESOURCES and width >= 76:
            hints.append(('I', 'usage'))
        if view == LIBRARY and item:
            hints.append(('X', 'stop') if 'server' in item else ('S', 'settings'))
    hints.append(('?', 'help'))
    if searching:
        hints = [('↑↓', 'select'), action] if item else []
        hints.extend([('Esc', 'back'), ('Ctrl-U', 'clear')])
    x = left
    for key, label in hints:
        if x + cells(key + label) + 1 > width - left:
            continue
        draw(window, height - 1, x, key, TEXT)
        draw(window, height - 1, x + cells(key) + 1, label, MUTED)
        x += cells(key + label) + (5 if width >= 88 else 3)
    if not searching and x + 7 < width - left:
        draw(window, height - 1, width - left - 6, 'Q', TEXT)
        draw(window, height - 1, width - left - 4, 'quit', MUTED)


def matches(item, record):
    name = item['model'].id
    if record['model'] != name and (name, record['model']) != (catalog.GPT_OSS_UNCENSORED, catalog.GPT_OSS_HERETIC_ALIAS):
        return False
    preset = item['preset']
    if not preset:
        return not record.get('preset_name')
    return (record.get('preset_name') == preset['name']
            or not record.get('preset_name') and record.get('options', {}) == preset['options'])


def recipe_rows(items, devices, records, cases):
    data, active = [], set()
    locations = {d.uuid: device_label(d) for d in devices}
    for i, item in enumerate(items):
        if server := item.get('server'):
            status = 'ready' if server['healthy'] and server['transport'] != 'process' else server['state']
            if server['healthy'] or server['state'] in runtime.ACTIVE:
                active.add(i)
                status = SYMBOLS['active'] + ' ' + status
            elif status == 'inactive':
                status = ''
            kind = 'Service' if server['transport'] in ('process', 'unknown') else 'MCP'
            data.append((item['label'], kind, server['transport'], status, kind, server['endpoint']))
            continue
        model = item['model']
        live = [r for r in records.values() if r['state'] in runtime.ACTIVE | {'unknown', 'failed'} and matches(item, r)]
        states = []
        for record in live:
            status = state_label(record)
            if status == 'ready':
                status = locations.get(record['gpu'], 'active')
                if pair := record.get('split'):
                    status += '+' + locations.get(pair[0], '?').removeprefix('GPU ')
            states.append(status)
        status = ', '.join(states)
        if any(r['state'] in runtime.ACTIVE for r in live):
            active.add(i)
            status = SYMBOLS['active'] + ' ' + status
        marked = dict(model=model.id, options=item['options']) in cases
        title = ('+ ' if marked else '') + item['label']
        engine = 'CTranslate2' if model.engine == 'Whisper' else model.engine
        data.append((title, engine, ' '.join(model.quant) or '—', status, item['kind'], model.id))
    return ('Recipe', 'Engine', 'Format', 'Device', 'Category', 'ID'), data, active


def package_rows(items):
    data = []
    for item in items:
        offer = item['package'] or {}
        local = item.get('binding', {})
        origin = local.get('origin') or offer.get('origin', {})
        source = origin.get('source', '—')
        if not origin and item['kind'] == 'Dependencies':
            source = local.get('binding', '—')
        version = local.get('library_version') or local.get('version') or offer.get('installed') or offer.get('version', '—')
        version = '—' if version == 'local' else version[:10] if len(version) == 40 else version
        if offer.get('installed') and offer['installed'] != offer['version']:
            version += ' ↑'
        if offer.get('dependency_error') or local.get('error'):
            version += ' !'
        data.append((item['label'], source, version, on_disk(item), local.get('reference', item['id'])))
    return ('Package', 'Source', 'Version', 'On disk', 'ID'), data, set()


def record_details(record):
    return '\n'.join([record.get('display_name', record['label']), state_label(record), '', record.get('endpoint', ''),
                      record['model'], record['unit'], record['instance'], record.get('health_error', '')])


def entry_details(view, item, device, records):
    if view == BENCHMARKS:
        return '\n'.join([item['id'], item['gpu'], f'{item["status"]}   {item["done"]} / {item["total"]}',
                          item.get('error', '')])
    offer = item['package']
    binding = item.get('binding', {})
    lines = [item['label'], item['kind'], binding.get('reference', item['id'])]
    if origin := binding.get('origin') or (offer or {}).get('origin'):
        lines += ['', origin['url'], origin['reference']]
        if origin.get('variant'):
            lines.append('Distribution    ' + origin['variant'])
        if origin.get('note'):
            lines.append(origin['note'])
        if binding:
            lines += ['The upstream copy is separate. Local contents have not been compared.']
    if binding:
        if binding['error']:
            lines.append(binding['error'])
        if fallback := binding.get('fallback'):
            lines += [f'Portable   {fallback["reference"]}', f'Fallback   {fallback["version"]}', fallback['url']]
        version = binding.get('library_version', binding['version'])
        if version != 'local':
            lines.append('Version    ' + version)
        if python := binding.get('python'):
            lines.append(f'Python     {python["provider"]}/{python["id"]} · reuse')
        if binding['libraries']:
            lines.append('Runtime    ' + ' · '.join(f'{k} {v}' for k, v in sorted(binding['libraries'].items())))
        if binding['dependencies']:
            dep = binding['dependencies'][0]
            if dep in ('imagegen', 'whisper'):
                lines.append('Service    ' + ('ImageGen' if dep == 'imagegen' else 'Whisper'))
            else:
                lines.append('Engine     shoo/' + dep)
        if binding['used_by']:
            lines.append('Used by    ' + ', '.join(binding['used_by']))
        if binding.get('files'):
            lines.extend(['', *binding['files']])
        if item['kind'] == 'Engine':
            states = [r for r in records.values() if r['state'] in runtime.ACTIVE and not r.get('package')
                      and r['engine'] == binding['binding']]
            lines.extend(['', *[f'{r["label"]}   {r["gpu"]}   :{r["port"]}' for r in states]])
    footprint = item.get('footprint', {})
    if item['local'] or offer.get('installed'):
        lines.extend(['', 'On disk   ' + on_disk(item)])
        if footprint.get('shared_bytes'):
            lines.append('Shared files counted elsewhere   ' + disk_size(footprint['shared_bytes']))
        if footprint.get('partial'):
            if item['local'] and item['kind'] == 'Engine' and not binding:
                lines.append('Launcher only · the environment may contain shared files.')
            else:
                lines.append('Partial size · only identifiable files are counted.')
        path = (offer or {}).get('directory') or footprint.get('path') or (offer or {}).get('installed_storage')
        if path and (binding or path != item['id']):
            lines.append(path)
    if not offer:
        if item['kind'] == 'Dependencies' and not binding.get('library'):
            lines.append('Private sandbox runtime.' if binding['managed'] else 'Existing interpreter · executable only.')
            return '\n'.join(lines)
        return '\n'.join([*lines, 'Local files stay under your control.'])
    if offer.get('adapter'):
        lines.append('Engine    ' + offer['adapter'])
    lines.extend(['', offer.get('dependency_error', ''), offer['permissions']])
    for candidate in item['variants']:
        build = candidate.settings['package']
        if offer.get('installed') and build.get('preview'):
            continue
        state = 'Registry' if build.get('preview') else 'Installed'
        lines.append(f'{state}   {build["artifact"]}   {build["engine"]}   {build["engine_version"]}')
    return '\n'.join([*lines, '', *[s['url'] for s in offer['sources']]])


def section_rows(title, fields, width, *, compact=False):
    """One block of cell-positioned text, usable alone or beside a second block."""
    fields = [(name, value) for name, value in fields if value is not None and value != '']
    if not fields:
        return []
    rows = [[(0, title, ACCENT)]] if title else []
    offset = min(max(14, max(cells(label) for label, _ in fields) + 2), width // 2, 18)
    for label, value in fields:
        start = offset if label else 0
        lines = wrap(value, width - start, limit=1 if compact else None)
        rows.append([(0, fit(label, start - 1), MUTED), (start, lines[0], TEXT)])
        rows.extend([(start, part, SOFT)] for part in lines[1:])
    return rows


def pair_rows(a, b, width):
    if width < 72 or not b:
        return section_rows(*a, width) + ([[]] + section_rows(*b, width) if b else [])
    divide = (width + 4) // 2
    first = section_rows(*a, divide - 4)
    second = section_rows(*b, width - divide)
    rows = [[] for _ in range(max(len(first), len(second)))]
    for i, row in enumerate(first):
        rows[i].extend(row)
    for i, row in enumerate(second):
        rows[i].extend((divide + x, text, role) for x, text, role in row)
    return rows


def info_rows(info, width, source):
    rows = []
    if info.warning:
        rows.extend([(0, part, ERROR)] for part in wrap(info.warning, width))
        rows.append([])
    if source:
        for name, values in info.sections:
            if name == 'Source' or name.startswith('Instance'):
                rows.extend(section_rows(name, values, width) + [[]])
        return rows
    rows.extend(pair_rows(*info.sections[:2], width))
    for title, fields in info.sections[2:]:
        if title == 'Source':
            fields = [(key, value) for key, value in fields if key in ('Repository', 'Weights', 'Location')]
        elif title.startswith('Instance'):
            fields = [(key, value) for key, value in fields if key != 'Unit']
        if not fields:
            continue
        if title == 'Launch settings' and width >= 72 and len(fields) > 3:
            n = (len(fields) + 1) // 2
            rows += [[], [(0, title, ACCENT)]] + pair_rows(('', fields[:n]), ('', fields[n:]), width)
        else:
            block = section_rows(title, fields, width)
            if block:
                rows.extend([[], *block])
    return rows


def paint_rows(window, top, left, rows):
    for y, row in enumerate(rows, top):
        for x, text, role in row:
            draw(window, y, left + x, text, role)


def rule(window, y, left, width):
    draw(window, y, left, ('─' if SYMBOLS['cursor'] == '›' else '-') * width, EDGE)


def recipe_card(window, info, actions, *, installed=False):
    """Keep content and its action labels together through resize and scrolling."""
    source = False
    scroll = 0
    more = any(name == 'Source' for name, _ in info.sections)
    while True:
        visible = begin(window, 'Esc back')
        if visible:
            height, width = window.getmaxyx()
            left = 4 if width >= 68 else 2
            space = width - 2 * left
            top = int(height >= 24)
            title = 'Recipe info' if installed else 'Recipe preview'
            status = info.status
            if status in ('Ready', 'Busy', 'Loading', 'Running'):
                status = SYMBOLS['active'] + ' ' + status
            draw(window, top, left, title, ACCENT)
            draw(window, top, width - left - cells(status), status, ERROR if status == 'Unavailable' else ACCENT)
            y = top + (2 if height >= 24 else 1)
            for part in wrap(info.title, space, limit=2):
                draw(window, y, left, part, EMPHASIS)
                y += 1
            draw(window, y, left, fit(info.subtitle, space), SOFT)
            rule(window, y + 1, left, space)
            y += 3 if height >= 24 else 2
            hints = [] if source else list(actions)
            if more:
                hints.append(('F2', 'overview' if source else 'source'))
            hints.append(('Esc', 'back'))
            rows = info_rows(info, space, source)
            footer = hint_rows(hints, space)
            if len(rows) > height - y - len(footer):
                footer = hint_rows([*hints, ('↑↓', 'scroll')], space)
            page = height - y - len(footer)
            scroll = min(max(0, scroll), max(0, len(rows) - page))
            paint_rows(window, y, left, rows[scroll:scroll + page])
            if len(rows) > page:
                bar = max(1, page * page // len(rows))
                start = y + (page - bar) * scroll // (len(rows) - page)
                for pos in range(start, start + bar):
                    draw(window, pos, width - 2, '│' if SYMBOLS['cursor'] == '›' else '|', ACCENT)
            draw_hints(window, height - len(footer), left, footer)
        key = keypress(window, visible)
        if key in (ESC, ord('q')):
            return
        if key == -1:
            continue
        if key == curses.KEY_F2 and more:
            source, scroll = not source, 0
        elif key in UP + DOWN or key in (curses.KEY_PPAGE, curses.KEY_NPAGE):
            scroll += (-1 if key in UP or key == curses.KEY_PPAGE else 1) * (1 if key in UP + DOWN else page)
        elif key in (curses.KEY_HOME, curses.KEY_END):
            scroll = 0 if key == curses.KEY_HOME else len(rows)
        elif not source:
            for name, _ in actions:
                if key in ENTER and name == 'Enter' or len(name) == 1 and key == ord(name.lower()):
                    return key


def result_summary(window, top, left, width, height, item, device, stats, *, compact=False):
    info = recipe_info.preview(item, device, stats)
    if compact:
        rule(window, top, left, width)
        draw(window, top + 1, left, fit(info.title, width), EMPHASIS)
        brief = ' · '.join(x for x in (item['kind'], item['engine'], item['quant'], item['profile']) if x)
        draw(window, top + 2, left, fit(brief, width), SOFT)
        if height > 3:
            text = info.warning or item['identity'] or item['description'] or item['weights']
            draw(window, top + 3, left, fit(text, width), ERROR if info.warning else MUTED)
        return
    lines = [[(0, fit(info.title, width), EMPHASIS)], [(0, fit(info.subtitle, width), MUTED)]]
    if info.warning:
        lines.append([])
        lines.extend([(0, text, ERROR)] for text in wrap(info.warning, width, limit=3))
    for title, fields in info.sections:
        if title == 'Source':
            fields = [('Repository', item['identity'] or item['weights']), ('Revision', item['revision'][:12])]
        block = section_rows(title, fields, width, compact=True)
        if block:
            lines.extend([[], *block])
    paint_rows(window, top, left, lines[:height])


def result_list(window, top, left, width, page, matches, cursor, scroll):
    scroll = min(max(0, len(matches) - page), min(cursor, max(scroll, cursor - page + 1)))
    show_size = width >= 54
    state_width = max(cells(row['state']) for row in matches)
    title_width = width - state_width - (13 if show_size else 2)
    draw(window, top, left, 'Recipe', MUTED)
    if show_size:
        draw(window, top, left + title_width + 2, 'Weights', MUTED)
    draw(window, top, left + width - state_width, 'Fit', MUTED)
    for i, row in enumerate(matches[scroll:scroll + page], scroll):
        y = top + 1 + i - scroll
        focus = i == cursor
        if focus:
            draw(window, y, left - 2, ' ' * (width + 3), ROW)
            draw(window, y, left - 2, '▎' if SYMBOLS['cursor'] == '›' else '>', ROW_FOCUS)
        name = fit(row['label'], title_width)
        draw(window, y, left, name, ROW if focus else TEXT)
        if show_size:
            size = disk_size(row['size']) if row['size'] else '—'
            draw(window, y, left + title_width + 2, size, ROW if focus else SOFT)
        color = ACCENT if row['state'] == 'Recommended' else MUTED
        draw(window, y, left + width - state_width, row['state'], ROW_FOCUS if focus else color)
    return scroll


class Interface:
    def __init__(self, window):
        self.window = window
        self.view = RESOURCES
        self.cursor = self.scroll = self.pan = 0
        self.device = gpu.cpu()
        self.devices = []
        self.records, self.stats = {}, {}
        self.groups, self.lines = [], []
        self.position = ('cpu', '')
        self.models, self.tools, self.jobs = [], [], []
        self.shelf = None
        self.search_mode = self.query = ''
        self.disks = self.disk_reading = None
        self.disk_at = self.sizes_at = 0
        self.category = self.focus_recipe = self.focus_service = ''
        self.catalog = self.by_device = None
        self.issue = self.catalog_error = ''
        self.note = ('Reading resources…', MUTED)
        self.cases, self.draft = [], dict(bench.DEFAULTS)
        self.placing = False
        self.task = self.extra = self.reading = None
        self.transfer = None
        self.refresh_at = self.poll_at = 0
        self.recovery = background(bench.recover)
        self.theme = saved_theme()
        self.preview_theme = None
        self.refresh()

    def refresh(self):
        self.catalog = background(library.read)
        self.refresh_at = self.poll_at = 0

    def open(self, view, *, placing=False):
        self.view, self.placing = view, placing
        self.search_mode = self.query = ''
        self.category = self.focus_recipe = self.focus_service = ''
        self.disk_at = 0
        self.cursor = self.scroll = self.pan = self.refresh_at = 0
        self.position = self.device.uuid, ''

    def select(self, device):
        if self.device.uuid != device.uuid:
            self.device = device
            self.position = device.uuid, ''
            self.scroll = 0
            self.by_device = None
            self.models = []
        else:
            self.device = device

    def poll(self):
        now = time.monotonic()
        if self.recovery and self.recovery.done():
            done, self.recovery = self.recovery, None
            if issues := done.result():
                self.note = (' · '.join(issues), ERROR)
        if self.task and self.task.done():
            done, self.task, self.transfer = self.task, None, None
            self.refresh()
            result = done.result()
            if isinstance(result, dict) and 'service' in result:
                self.open(LIBRARY)
                self.category = 'MCP'
                self.focus_service = result['service']
                self.note = (result['message'], OK)
            elif isinstance(result, dict) and 'saved' in result:
                row = result['saved']
                self.select(next((d for d in self.devices if d.uuid == row['device']), self.device))
                self.open(LIBRARY)
                self.focus_recipe = 'recipe/' + row['name']
                self.note = ('Recipe saved · Enter to start', OK)
            elif isinstance(result, dict) and 'instance' in result:
                self.open(RESOURCES)
                self.note = (f'{result["label"]} · {state_label(result)}', OK)
            else:
                self.note = (result if isinstance(result, str) else 'Done', OK)
        if self.reading and self.reading.done():
            done, self.reading = self.reading, None
            self.poll_at = now + 2
            old = self.device.uuid if self.devices else None
            self.devices, self.issue, self.records, self.stats = done.result()
            self.groups = resources.allocations(self.devices, list(self.records.values()), self.stats)
            self.select(next((d for d in self.devices if d.uuid == old), self.devices[0]))
            if self.note[0] == 'Reading resources…':
                self.note = ('', MUTED)
        if self.reading is None and now >= self.poll_at:
            self.reading = background(poll_resources)
        if self.catalog and self.catalog.done():
            done, self.catalog = self.catalog, None
            self.shelf = done.result()
            self.catalog_error = self.shelf['error']
            self.disk_at = self.sizes_at = 0
            self.by_device = None
        if self.disk_reading and self.disk_reading.done():
            done, self.disk_reading = self.disk_reading, None
            self.disk_at = now + 2
            components, sizes, disks = done.result()
            if components is None:
                self.disks = disks
                if self.view == PACKAGES:
                    self.disk_at = 0
            elif components is self.shelf['inventory']:
                self.disks = disks
                for item, size in zip(components, sizes):
                    item['footprint'] = size
            else:
                self.disk_at = 0
        if self.view == RESOURCES and self.disk_reading is None and now >= self.disk_at:
            self.disk_reading = background(lambda: (None, None, storage.volumes([])))
        elif self.view == PACKAGES and self.shelf and self.disk_reading is None and now >= self.disk_at:
            components = self.shelf['inventory']
            measure = now >= self.sizes_at or any('footprint' not in c for c in components)
            if measure:
                self.sizes_at = now + 30
            self.disk_reading = background(partial(read_storage, components, measure))
        if self.by_device is None and self.devices and self.shelf is not None:
            self.by_device = background(partial(library.ready, self.shelf, self.device))
        if self.by_device and self.by_device.done():
            done, self.by_device = self.by_device, False
            self.models = done.result()
            if self.focus_recipe and not self.catalog:
                self.cursor = next((i for i, row in enumerate(self.models) if row['id'] == self.focus_recipe), 0)
                self.focus_recipe = ''
        if self.extra and self.extra.done():
            done, self.extra = self.extra, None
            self.refresh_at = now + 2 if self.extra_view == self.view else 0
            if self.extra_view == LIBRARY:
                self.tools = [dict(id=k, label=k, server=v,
                                   kind='Service' if v['transport'] in ('process', 'unknown') else 'MCP')
                              for k, v in done.result().items()]
                if self.focus_service and self.view == LIBRARY:
                    for index, tool in enumerate(self.filtered(self.tools)):
                        if tool['id'] == self.focus_service:
                            self.cursor, self.focus_service = index, ''
                            break
            else:
                self.jobs = done.result()
        if self.extra is None and self.view in (LIBRARY, BENCHMARKS) and now >= self.refresh_at:
            self.extra_view = self.view
            self.extra = background(mcp.status_records if self.view == LIBRARY else bench.jobs)

    def filtered(self, items):
        return [row for row in items if not self.category or row['kind'] == self.category]

    def package_items(self):
        if not self.shelf:
            return []
        if self.search_mode:
            return library.search(self.shelf['inventory'], self.query)
        return self.filtered(self.shelf['inventory'])

    def close_search(self):
        self.search_mode = self.query = ''
        self.cursor, self.scroll, self.pan = self.inventory_position

    def search_key(self, key):
        if key == ESC:
            self.close_search()
            return -1
        if isinstance(key, str):
            self.query = (self.query + key)[:1024]
        elif key in BACKSPACE:
            self.query = self.query[:-1]
        elif key == 21:  # Ctrl-U
            self.query = ''
        else:
            return key if self.search_mode == 'recipes' else {2: ord(' '), 20: ord('t')}.get(key, key)
        self.cursor = self.scroll = self.pan = 0
        self.note = ('', MUTED)
        return -1

    def installed_info(self, item):
        window = self.window
        records = [] if item.get('server') else [
            r for r in self.records.values() if matches(item, r) and r['state'] in runtime.ACTIVE | {'unknown', 'failed'}]
        info = preview(window, 'Recipe info', partial(recipe_info.installed, item, self.device, self.devices,
                                                       records, self.stats))
        if not info:
            return
        actions = []
        if not self.task:
            server = item.get('server')
            if server:
                can_start = not server.get('error') and server['state'] not in runtime.ACTIVE
            else:
                can_start = not any(r['gpu'] == self.device.uuid and runtime.reusable(r, item['model'], item['options'])
                                    for r in records)
            if can_start:
                actions.append(('Enter', 'start'))
            if not server:
                actions.append(('S', 'settings'))
            if records or server and server.get('unit'):
                actions.append(('L', 'logs'))
        key = recipe_card(window, info, actions, installed=True)
        if key == ord('l') and not item.get('server'):
            return self.log_or_stop(key, item, instances=records)
        if key is not None:
            return self.recipe(key, item)

    def draw_recipes(self, note):
        window = self.window
        height, width = window.getmaxyx()
        left = 4 if width >= 68 else 2
        span = width - 2 * left
        if self.results_for != self.device.uuid:
            self.results_for = self.device.uuid
            self.recipe_search = background(partial(recipes.search, self.device))
            self.cursor = self.scroll = self.pan = 0
            self.found = []
        if self.recipe_search and self.recipe_search.done():
            result, self.recipe_search = self.recipe_search, None
            try:
                self.found = result.result()
            except FAILURES as exc:
                self.note = note = (str(exc), ERROR)
        query = self.query.strip()
        direct = self.direct = query.startswith(('https://', 'github/', 'shoo/', 'hf/')) or query.endswith('.toml')
        matches = [] if direct else recipes.filter_rows(self.found, query)
        self.cursor = min(self.cursor, max(0, len(matches) - 1))
        item = matches[self.cursor] if matches else None
        top = int(height >= 24)
        gap = 2 if height >= 22 else 1
        draw(window, top, left, 'Find recipe', EMPHASIS)
        if matches:
            count = f'{self.cursor + 1} / {len(matches)}'
            draw(window, top, width - left - len(count), count, MUTED)
        search_line(window, top + gap, self.query, self.device, 'Name, file, link or hf/owner/model')
        if width >= 68 and self.device.uuid != 'cpu':
            target = device_label(self.device)
            model = fit(self.device.label, span - len(target) - 50)
            if model and max(cells(self.query), 36 if not self.query else 0) + len(model) + 32 < width:
                draw(window, top + gap, width - left - len(target) - cells(model) - 3, model, SOFT)
        first = top + 2 * gap
        hints = [('Enter', 'review' if direct else 'info'), ('←→', 'device'), ('Esc', 'back')]
        if item:
            if not item['issue']:
                hints.append(('Ctrl-B', 'install'))
            if item.get('profiles'):
                hints.append(('Ctrl-P', 'profile'))
        hints += [('Ctrl-N', 'build'), ('Ctrl-R', 'catalog')]
        footer = hint_rows(hints, span)
        bottom = height - len(footer)
        draw_hints(window, bottom, left, footer)
        if note[0]:
            bottom -= 1
            draw(window, bottom, left, fit(note[0], span), note[1])
        self.columns = 1
        self.page = max(1, bottom - first - 1)
        if not item:
            hint = 'Reading catalog…' if self.recipe_search else 'No matching recipes'
            if direct:
                hint = 'Enter to review · may fetch metadata'
            draw(window, first, left, fit(hint, span), SOFT)
            return
        compact = width < 94
        if compact:
            self.page -= 4
            list_width = span
            result_summary(window, bottom - 4, left, span, 4, item, self.device, self.stats, compact=True)
        else:
            list_width = (span - 5) // 2
            x = left + list_width + 5
            height = bottom - first
            result_summary(window, first, x, span - list_width - 5, height, item, self.device, self.stats)
            for y in range(first, bottom - 1):
                draw(window, y, x - 3, '│' if SYMBOLS['cursor'] == '›' else '|', EDGE)
        self.scroll = result_list(window, first, left, list_width, self.page, matches, self.cursor, self.scroll)
        return item

    def custom_recipe(self, item):
        if not self.shelf or self.catalog:
            raise ShooError('Reading available weights. Try again in a moment.')
        choices = [c for c in self.shelf['components'] if c['kind'] == 'Weights' and c['variants']]
        if not choices:
            raise ShooError('No weights available for a custom recipe.')
        component = next((c for c in choices if item and any(m.id == item['model_id'] for m in c['variants'])), None)
        if component is None:
            n = choose(self.window, 'Choose weights', [], [c['label'] for c in choices])
            if n is None:
                return
            component = choices[n]
        return compose(self.window, component, self.devices, self.device)

    def find_recipe(self, key, item):
        window, device = self.window, self.device
        if key == 18:  # Ctrl-R
            source = edit_text(window, 'Refresh recipe catalog', '',
                               hints=('github/owner/repo or HTTPS recipes.toml', 'Enter downloads only recipe metadata.'))
            if source:
                def update():
                    from . import recipe_sources
                    rows = recipe_sources.refresh(source.strip(), validate=recipes.parse)
                    return f'Updated {len(rows)} recipes · / to search'
                return update
            return
        if key not in ENTER and key not in (2, 14, 16, curses.KEY_F2):
            return
        if not item and self.recipe_search and not self.direct:
            rows = preview(window, 'Reading catalog', self.recipe_search.result)
            if rows is None:
                return
            self.recipe_search, self.found = None, rows
            candidates = recipes.filter_rows(rows, self.query.strip())
            item = candidates[0] if candidates else None
        if key == 14:  # Ctrl-N
            return self.custom_recipe(item)
        source = item['id'] if item else self.query.strip()
        if not source or not self.devices or not item and not self.direct:
            return
        if item and (key in ENTER or key == curses.KEY_F2):
            actions = []
            if not item['issue']:
                actions.extend([('Enter', 'install'), ('R', 'install & start')])
            if item['profiles']:
                actions.append(('P', 'profile'))
            if item['kind'] != 'MCP' and not item['installed'] and not item['issue']:
                actions.append(('M', 'disk'))
            key = recipe_card(window, recipe_info.preview(item, device, self.stats), actions)
            if key is None:
                return
        elif key == curses.KEY_F2:
            return
        entry = preview(window, 'Read recipe', partial(recipes.load, source, item['sha256'] if item else ''))
        if not entry:
            return
        requested = storage = replace = ''
        tool = entry.get('kind') == 'mcp'
        if key in (16, ord('p')) and not tool:
            profiles = ['Automatic', *[p['id'] for p in entry['recipe'].get('profiles', [])]]
            selected = choose(window, 'Profile', [line(entry['recipe']['name'], device_label(device))], profiles)
            if selected is None:
                return
            requested = profiles[selected] if selected else ''
        if key == ord('m') and not tool:
            storage = select_storage(window, '')
            if not storage:
                return
        launch = key == ord('r')
        if launch and not tool and (live := runtime.on_device(self.records, device, live=True)):
            choices = ['Install only', *['Replace ' + r['label'] for r in live]]
            choice = choose(window, 'Device in use', [line(device_label(device))], choices)
            if choice is None:
                return
            if choice:
                replace = live[choice - 1]['unit']
            else:
                launch = False
        return review_recipe(window, entry, device, requested=requested, storage=storage, launch=launch, replace=replace)

    def transfer_status(self, width):
        progress = self.transfer.snapshot() if self.transfer else None
        if not progress or progress.total and progress.done == progress.total:
            return ''
        hint = '' if self.transfer.cancelled else '   ^X cancel'
        return self.transfer.format(width - len(hint)) + hint

    def draw(self):
        window = self.window
        height, width = window.getmaxyx()
        warning = self.issue or self.catalog_error or ' · '.join(self.stats.get('errors', []))
        note = self.note if self.note[0] else (warning, ERROR)
        if status := self.transfer_status(width - (8 if width >= 68 else 4)):
            note = (status, BUSY)
        if self.search_mode == 'recipes':
            return self.draw_recipes(note)
        reserved = 1 + int(bool(self.preview_theme or self.cases or note[0]))
        top = int(height >= (25 if self.view == LIBRARY else 24))
        first = top + 1 + int(height >= 22)
        if self.view == RESOURCES:
            self.page = height - first - reserved
            self.lines = resource_lines(self.groups, self.page)
            if not any(row_id(row) == self.position for row in self.lines):
                self.position = self.device.uuid, ''
            item = next((row for row in self.lines if row_id(row) == self.position), None)
            active = sum(r['state'] in runtime.ACTIVE for r in self.records.values())
            count = f'{active} running' if active else ''
            self.scroll = draw_resources(window, self.lines, self.position, first, self.page, self.scroll)
            room = self.page - len(self.lines) - 1
            if room > 0 and self.lines and self.disks is not None:
                disk_summary(window, first + len(self.lines) + 1, self.disks[:room], None)
        else:
            if self.view == LIBRARY:
                first = summary(window, first, self.groups, self.device) + int(height >= 22)
                items = self.filtered(self.models if self.placing else self.models + self.tools)
                headers, rows, active = recipe_rows(items, self.devices, self.records, self.cases)
            elif self.view == PACKAGES:
                items = self.package_items()
                selected = items[min(self.cursor, len(items) - 1)] if items else {}
                mount = selected.get('footprint', {}).get('mount')
                first = disk_summary(window, first, self.disks, mount) + int(height >= 22)
                if self.search_mode:
                    search_line(window, first, self.query, self.device)
                    first += 1 + int(height >= 22)
                headers, rows, active = package_rows(items)
            else:
                items = self.jobs
                headers = ('Job', 'Progress', 'Status', 'Device')
                rows = [(j['id'], f'{j["done"]}/{j["total"]}', j['status'], j['gpu']) for j in items]
                active = {i for i, j in enumerate(items) if j['status'] in {'running', 'queued'}}
            self.page = max(1, height - first - 1 - reserved)
            self.cursor = min(self.cursor, max(0, len(rows) - 1))
            sections = [package_section(item['kind']) for item in items] if self.view == PACKAGES else []
            if rows or self.view != PACKAGES:
                self.scroll = table(window, first, self.page, headers, rows, self.cursor, self.scroll, self.pan, active, sections)
            self.columns = len(headers) - 1
            item = items[self.cursor] if items else None
            count = f'{self.cursor + 1} / {len(rows)}' if rows else ''
            if self.category and self.view == LIBRARY:
                count = (self.category + '   ' + count).strip()
            if not rows:
                if self.view == PACKAGES:
                    empty = 'No matching packages' if self.search_mode else 'No installed packages'
                    if self.category and not self.search_mode:
                        empty = f'{package_section(self.category)} · None installed · F to filter'
                    draw(window, first, 4 if width >= 68 else 2, empty, MUTED)
                else:
                    text = {LIBRARY: 'No recipes · A to install',
                            BENCHMARKS: 'B to configure a run' if self.cases else 'Mark recipes with Space in Recipes.'}
                    draw(window, first + 2, 2, text[self.view], MUTED)
        draw_tabs(window, self.view, count, top)
        if self.preview_theme:
            theme_bar(window, self.preview_theme)
        else:
            draw_footer(window, self.view, note, self.cases, item, searching=bool(self.search_mode))
        return item

    def theme_key(self, key):
        if not self.preview_theme:
            if curses.has_colors() and curses.COLORS >= 256:
                self.preview_theme = self.theme
            else:
                self.note = ('Terminal theme · custom themes require 256 colors', MUTED)
            return
        if key in ENTER:
            try:
                runtime.write_json(catalog.CONFIG.with_name('theme.json'), self.preview_theme)
                self.theme = self.preview_theme
                self.note = ('', MUTED)
            finally:
                self.preview_theme = None
                apply_theme(self.window, self.theme)
        elif key in (ESC, ord('q')):
            self.preview_theme = None
            apply_theme(self.window, self.theme)
        elif key in UP + DOWN + (9, curses.KEY_RIGHT, curses.KEY_LEFT, curses.KEY_BTAB):
            step = -1 if key in UP + (curses.KEY_LEFT, curses.KEY_BTAB) else 1
            self.preview_theme = THEMES[(THEMES.index(self.preview_theme) + step) % len(THEMES)]
            apply_theme(self.window, self.preview_theme)

    def move(self, key):
        targets = [row_id(r) for r in self.lines if row_id(r)] if self.view == RESOURCES else []
        cursor = targets.index(self.position) if self.position in targets else self.cursor
        if key in (curses.KEY_HOME, curses.KEY_END):
            cursor = 0 if key == curses.KEY_HOME else 10**9
        else:
            sign = -1 if key in UP or key == curses.KEY_PPAGE else 1
            cursor = max(0, cursor + sign * (1 if key in UP + DOWN else self.page))
        if targets:
            target = targets[min(cursor, len(targets) - 1)]
            self.select(next(d for d in self.devices if d.uuid == target[0]))
            self.position = target
        else:
            self.cursor = cursor

    def navigate(self, key):
        if key in (ord('\t'), curses.KEY_BTAB):
            step = -1 if key == curses.KEY_BTAB else 1
            self.open((self.view + step) % len(PAGES))
        elif ord('1') <= key <= ord('4'):
            self.open(key - ord('1'))
        elif key in UP + DOWN or key in (curses.KEY_NPAGE, curses.KEY_PPAGE, curses.KEY_HOME, curses.KEY_END):
            self.move(key)
        elif self.view != RESOURCES and key in (ord('['), curses.KEY_SLEFT, ord(']'), curses.KEY_SRIGHT):
            self.pan = (self.pan + (-1 if key in (ord('['), curses.KEY_SLEFT) else 1)) % self.columns
        elif self.devices and key in (curses.KEY_RIGHT, curses.KEY_LEFT, ord('c')):
            index = self.devices.index(self.device)
            if key == ord('c'):
                index = 0 if self.device.uuid == 'cpu' else len(self.devices) - 1
            else:
                index += -1 if key == curses.KEY_LEFT else 1
            self.select(self.devices[index % len(self.devices)])
            self.position = self.device.uuid, ''
        elif key == ord('r'):
            self.refresh()
        elif key == ord('?'):
            viewer(self.window, PAGES[self.view], 'Tab / Shift-Tab   Next / previous tab\n1–4   Select tab\n↑↓   Move\n' +
                   '\n'.join(f'{k:8}  {v}' for k, v in HINTS[self.view] + COMMON))
        else:
            return False
        return True

    def launch_device(self, record):
        device = next((d for d in self.devices if d.uuid == record['gpu']), None)
        if not device:
            raise ShooError('Launch device unavailable.')
        return device

    def log_or_stop(self, key, item, *, instances=None):
        if self.view == RESOURCES and item and item[2]:
            record = item[2]['record']
        elif self.view == RESOURCES and key == ord('x'):
            raise ShooError('Select a running model to stop it.')
        else:
            rows = instances if instances is not None else runtime.on_device(self.records, self.device)
            if instances is None and self.view == LIBRARY and item:
                rows = [r for r in rows if matches(item, r)]
            if not rows:
                raise ShooError('No model on this device.')
            n = choose(self.window, 'Select instance', [], [f'{r["label"]}  {r["unit"]}' for r in rows]) if len(rows) > 1 else 0
            if n is None:
                return
            record = rows[n]
        if key == ord('x'):
            if record.get('split') and record['gpu'] != self.device.uuid:
                raise ShooError('Stop this instance on ' + device_label(self.launch_device(record)) + '.')
            return partial(runtime.stop, self.launch_device(record), expected=record['unit'])
        text = preview(self.window, 'Logs', partial(logs, record, 200))
        if text is not None:
            viewer(self.window, record['label'], text, end=True)

    def recipe(self, key, item):
        window, device = self.window, self.device
        if server := item.get('server'):
            name = server['name']
            if server.get('error'):
                raise ShooError(server['error'])
            if key == ord('l'):
                text = preview(window, 'Logs', partial(mcp.logs, name, 200))
                if text is not None:
                    viewer(window, name, text, end=True)
            elif key in ENTER:
                return partial(mcp.start, name)
            elif key in (ord('x'), ord('s')):
                return partial(mcp.stop if key == ord('x') else mcp.restart, name)
            return
        if self.by_device is not False or self.catalog:
            raise ShooError('Reading available recipes. Try again in a moment.')
        model, saved = item['model'], item['preset']
        if key == ord('g'):
            return split_action(window, item, device, self.devices, self.records)
        if key in (ord('e'), ord('n')):
            component = next((c for c in self.shelf['components'] if model in c['variants']), None)
            if component is None:
                raise ShooError('The package catalog changed. Refresh Dependencies.')
            if key == ord('n'):
                component = dict(component, label=item['label'] + ' copy')
            elif saved:
                device = next((d for d in self.devices if d.uuid == saved['device']), device)
            return compose(window, component, self.devices, device, saved if key == ord('e') else None,
                           item['options'], model)
        if key == ord('d'):
            if not saved:
                raise ShooError('This recipe comes from installed components. Manage them in Dependencies.')
            if viewer(window, 'Forget recipe', saved['name'] + '\n\nWeights and engine stay installed.', approve='forget'):
                return partial(presets.remove, saved['name'], expected=saved)
        if key in (ord('s'), curses.KEY_F2):
            if show_model_settings(window, model, device, saved, self.devices):
                self.refresh()
                self.note = ('Settings saved · Enter to start', OK)
        elif key == ord('v'):
            options = select_profile(window, model, device)
            if options is not None:
                if saved:
                    return partial(presets.update_options, saved, model, device, options, self.devices)
                runtime.save_model_options(model, device, options, expected=item['options'], reset=True)
                self.refresh()
                self.note = ('Profile saved · S to edit', OK)
        elif key in (ord(' '), ord('t')):
            options = select_profile(window, model, device) if key == ord('t') else item['options']
            if options is not None:
                self.note = (toggle_case(self.cases, model, options), OK)
        elif key in ENTER:
            return place(window, item, device, self.records)

    def component(self, key, item):
        if self.catalog or not self.devices:
            raise ShooError('Reading components. Try again in a moment.')
        if key in (ord('z'), ord('d'), ord('m')):
            if item['local']:
                raise ShooError('Local files stay under your control.')
            if key == ord('m'):
                return move_package(self.window, item)
            return manage(self.window, item['package'], key)
        if item['kind'] == 'Weights' and key in (ord(' '), ord('t')):
            variants = [m for m in item['variants'] if m.id in self.shelf['models']]
            model = library.choices(dict(item, variants=variants), self.device)[0]
            options = select_profile(self.window, model, self.device) if key == ord('t') else selection.options(model, self.device)
            if options is not None:
                self.note = (toggle_case(self.cases, model, options), OK)

    def action(self, key, item):
        window, device = self.window, self.device
        details = key == ord('i') or self.view == PACKAGES and key in (*ENTER, curses.KEY_F2)
        if details and self.note[1] == ERROR and self.note[0]:
            viewer(window, 'Error', self.note[0])
            self.note = ('', MUTED)
            return
        if not self.task:
            self.note = ('', MUTED)
        if self.navigate(key):
            return
        if self.search_mode == 'recipes':
            if not self.task:
                return self.find_recipe(key, item)
            return
        if details and item:
            if self.view == LIBRARY:
                return self.installed_info(item)
            if self.view == RESOURCES:
                viewer(window, 'Memory and processes', usage_details(item[1], self.stats))
            else:
                text = entry_details(self.view, item, device, self.records)
                if self.view == PACKAGES and self.disks:
                    text += '\n\nFile systems'
                    for disk in self.disks:
                        used, total, free = (disk_size(disk[key]) for key in ('used', 'total', 'free'))
                        text += f'\n{disk["path"]}   {used} / {total}   {free} free'
                viewer(window, PAGES[self.view], text)
            return
        if self.task:
            return
        if key == curses.KEY_F3 or (self.view == RESOURCES and key == ord('v')):
            return preset_menu(window, self.devices)
        if self.view in (LIBRARY, PACKAGES) and key == ord('f'):
            kinds = library.CATEGORIES if self.view == LIBRARY else tuple(library.KINDS.values())
            choices = ['All', *[k for k in kinds if not self.placing or k not in ('MCP', 'Service')]]
            labels = [package_section(k) for k in choices] if self.view == PACKAGES else choices
            n = choose(window, 'Category' if self.view == LIBRARY else 'Filter packages', [], labels,
                       choices.index(self.category or 'All'))
            if n is not None:
                self.category = choices[n] if n else ''
                self.cursor = self.scroll = self.pan = 0
            return
        if self.view == LIBRARY and key in (ord('/'), ord('a'), 6):
            self.inventory_position = self.cursor, self.scroll, self.pan
            self.cursor = self.scroll = self.pan = 0
            self.search_mode = 'recipes'
            self.query = self.results_for = ''
            return
        if self.view == PACKAGES and key == ord('s'):
            self.inventory_position = self.cursor, self.scroll, self.pan
            self.cursor = self.scroll = self.pan = 0
            self.search_mode = 'inventory'
            self.query = ''
            return
        if key == ord('b'):
            if not self.cases:
                self.open(LIBRARY)
                self.note = ('Space to select models · B to review the plan', SOFT)
                return
            return configure_bench(window, self.cases, device, self.draft)
        if self.view == LIBRARY and self.by_device is not False and self.category not in ('MCP', 'Service'):
            return
        if self.view == LIBRARY and (not item or 'server' in item):
            return self.recipe(key, item) if item else None
        if self.view in (RESOURCES, LIBRARY) and self.devices:
            if key in (ord('l'), ord('x')):
                return self.log_or_stop(key, item)
            if key == ord('p'):
                if (requested := input_power(window, device)) is not None:
                    return partial(runtime.limit, device, requested)
                return
        if not item:
            return
        if self.view == RESOURCES:
            if key in ENTER:
                if item[0] == 'model':
                    viewer(window, 'Instance', record_details(item[2]['record']))
                elif item[0] == 'place':
                    self.open(LIBRARY, placing=True)
                else:
                    viewer(window, 'Device', usage_details(item[1], self.stats))
            elif key in (ord('s'), curses.KEY_F2) and item[2]:
                record = item[2]['record']
                model = catalog.discover(include_alternates=True).get(record['model'])
                if model:
                    saved = next((p for p in presets.items() if p['name'] == record.get('preset_name')
                                  and p['model'] == model.id), None)
                    if record.get('preset_name') and not saved:
                        raise ShooError('This recipe changed. Open Recipes to edit its settings.')
                    if show_model_settings(window, model, self.launch_device(record), saved, self.devices):
                        self.refresh()
        elif self.view == LIBRARY:
            return self.recipe(key, item)
        elif self.view == PACKAGES:
            return self.component(key, item)
        elif self.view == BENCHMARKS:
            job = item['id']
            if key in ENTER:
                text = preview(window, 'Report', partial(bench.report, job))
                if text is not None:
                    viewer(window, job, text)
            elif key == ord('x'):
                return partial(bench.cancel, job)
            elif key == ord('v'):
                return approve_plan(window, bench.job_plan(job), job)
            elif key == ord('s'):
                rank = int(edit_text(window, 'Result number in the report', '1'))
                return partial(bench.save, job, rank=rank)

    def run(self):
        window = self.window
        curses.set_escdelay(25)
        try:
            curses.curs_set(0)
        except curses.error:
            pass
        if not curses.has_colors() or curses.COLORS < 256 or curses.termname() == b'linux':
            SYMBOLS.update(SIMPLE_SYMBOLS)
        apply_theme(window, self.theme)
        window.keypad(True)
        window.timeout(140)
        with ThreadPoolExecutor(max_workers=1) as pool:
            while True:
                try:
                    self.poll()
                except FAILURES as exc:
                    self.note = (str(exc), ERROR)
                typing = bool(self.search_mode) and not self.preview_theme
                visible = begin(window, 'Esc back' if self.preview_theme or typing else 'Q quit')
                item = self.draw() if visible else None
                blind = (ESC,) if self.preview_theme or typing else (ESC, ord('q'))
                key = keypress(window, visible, blind, typing=typing)
                if typing:
                    key = self.search_key(key)
                if key == -1:
                    continue
                try:
                    if key == 24 and self.transfer_status(80):
                        self.transfer.cancel()
                    elif self.preview_theme or key in THEME_KEYS:
                        self.theme_key(key)
                    elif key == ESC and self.placing:
                        self.open(RESOURCES)
                    elif key in (ESC, ord('q')):
                        if not self.task:
                            return
                        self.note = ('Waiting for the current operation', BUSY)
                    else:
                        action = self.action(key, item)
                        if callable(action):
                            if self.search_mode:
                                self.close_search()
                            self.transfer = transfers.Transfer()
                            self.task = pool.submit(run_action, self.transfer, action)
                            self.note = ('Working…', BUSY)
                except FAILURES as exc:
                    self.note = (str(exc), ERROR)


def run_action(transfer, action):
    with transfer:
        return action()


def interface(window):
    Interface(window).run()


def run():
    return curses.wrapper(interface)
