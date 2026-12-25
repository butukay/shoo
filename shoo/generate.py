"""One local inference request, without installing or starting anything."""

from uuid import uuid4

import http.client
import json
import math
import sys

from . import transports, ShooError, gateway, image

TEXT_PROMPT = 'Say hello in one short sentence.'
IMAGE_PROMPT = 'A small red cabin by a mountain lake at sunrise, soft watercolor.'
MAX_REPLY = 16 * 1024 * 1024


def add_cli(commands):
    test = commands.add_parser('test', help='Try a running text or image model',
                               description='Generate one reply or PNG from an already running model.',
                               usage='shoo test [text|image] [PROMPT ...] [options]',
                               epilog='Examples: shoo test "Hello"  ·  shoo test image "A red fox" -o fox.png')
    test.add_argument('prompt', nargs='*', metavar='PROMPT', help='Use - for stdin or omit for a sample prompt')
    kind = test.add_mutually_exclusive_group()
    kind.add_argument('--text', action='store_true', help='Generate a text reply (default)')
    kind.add_argument('--image', action='store_true', help='Generate a PNG (same as shoo test image)')
    test.add_argument('-m', '--model', help='Running model or package ID')
    test.add_argument('--instance', help='Instance ID from shoo instances')
    test.add_argument('-n', '--max-tokens', type=int, help='Text output limit (default 1024)')
    test.add_argument('-o', '--output', help='New PNG file or directory')
    test.add_argument('-W', '--width', type=int, help='Image width (default 512)')
    test.add_argument('-H', '--height', type=int, help='Image height (default 512)')
    test.add_argument('-s', '--seed', type=int, help='Sampling seed')
    test.add_argument('--timeout', type=float, default=image.DEFAULT_TIMEOUT, help='Request timeout in seconds')
    test.add_argument('--json', action='store_true', help='Print one JSON result instead of streaming text or a file path')


def _target(args, kind):
    model, record, error = gateway.resolve_target(args.model, kind, args.instance)
    if error:
        _, code, message = error
        if code == 'ambiguous_model':
            raise ShooError('Several models match. Use --model ID or --instance ID from shoo instances.')
        if code == 'model_not_running' and not (args.model or args.instance):
            example = 'flux' if kind == 'image' else 'qwen-chat --device cpu'
            raise ShooError(f'No {kind} model is running. Start one in Recipes or try shoo run {example} --wait.')
        raise ShooError(message + ' Check shoo instances.')
    if not record.get('cgroup'):
        raise ShooError('Could not verify the local model endpoint.')
    return model, record


def _content(frame, streaming):
    if not isinstance(frame, dict) or 'error' in frame:
        raise ShooError('The model returned an error.')
    choices = frame.get('choices')
    if choices == [] and streaming:
        return ''
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        raise ShooError('Invalid chat response.')
    message = choices[0].get('delta' if streaming else 'message')
    if not isinstance(message, dict) or not isinstance(message.get('content'), (str, type(None))):
        raise ShooError('Invalid chat message.')
    # Role, reasoning and finish frames may have no visible answer.
    return message.get('content') or ''


def _chunks(response):
    if response.status != 200:
        raise ShooError(f'Chat request failed with HTTP {response.status}.')
    if response.headers.get_content_type() != 'text/event-stream':
        data = response.read(MAX_REPLY + 1)
        if len(data) > MAX_REPLY:
            raise ShooError('Chat response too large.')
        yield _content(json.loads(data), False)
        return
    size = 0
    while line := response.readline(1 << 20):
        size += len(line)
        if len(line) >= 1 << 20 or size > MAX_REPLY:
            raise ShooError('Chat stream too large.')
        if not line.startswith(b'data:'):
            continue
        data = line[5:].strip()
        if data == b'[DONE]':
            return
        if data:
            yield _content(json.loads(data), True)
    raise ShooError('Chat stream ended before [DONE].')


def _chat(args, prompt):
    if args.max_tokens is not None and args.max_tokens <= 0:
        raise ShooError('Use a positive token limit.')
    model, record = _target(args, 'chat')
    payload = dict(model=gateway._upstream_model_id(model, record), stream=not args.json,
                   messages=[dict(role='user', content=prompt)], max_tokens=args.max_tokens or 1024)
    if args.seed is not None:
        payload['seed'] = args.seed
    headers = {'Content-Type': 'application/json', 'Accept': 'application/json' if args.json else 'text/event-stream'}
    chunks = []
    try:
        with transports.connection(record['port'], args.timeout, cgroup=record['cgroup']) as conn:
            conn.request('POST', '/v1/chat/completions', json.dumps(payload).encode(), headers)
            with conn.getresponse() as response:
                for text in _chunks(response):
                    if not text:
                        continue
                    text = ''.join(c for c in text if c.isprintable() or c in '\n\t')
                    chunks.append(text)
                    if not args.json:
                        print(text, end='', flush=True)
    except (ValueError, RecursionError, http.client.HTTPException):
        raise ShooError('Invalid response from the chat model.') from None
    finally:
        if not args.json and chunks and not chunks[-1].endswith('\n'):
            print()
    answer = ''.join(chunks)
    if not answer.strip():
        raise ShooError('No text returned. Try a larger --max-tokens value.')
    return dict(text=answer, model=model.id, instance=record['instance'])


def _picture(args, prompt):
    if args.max_tokens is not None:
        raise ShooError('--max-tokens is for text generation.')
    if args.output == '-':
        raise ShooError('Use a file or directory for PNG output.')
    output = image.target_path(args.output, f'shoo-{uuid4().hex[:12]}.png')
    if output.exists() or output.is_symlink():
        raise ShooError('Output already exists. Choose another PNG path with -o.')
    _, record = _target(args, 'image')
    return image.generate(prompt, record=record, output=output, overwrite=False, timeout=args.timeout,
                          width=512 if args.width is None else args.width, height=512 if args.height is None else args.height,
                          seed=image.DEFAULT_SEED if args.seed is None else args.seed)


def run_cli(args):
    from .cli import output

    words = args.prompt
    picture = args.image or args.output is not None
    if (args.text and picture) or (not picture and (args.width is not None or args.height is not None)):
        raise ShooError('Use shoo test image for PNG output and dimensions.')
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        raise ShooError('Timeout must be a positive number.')
    if words == ['-']:
        prompt = sys.stdin.read(16001)
    elif words:
        prompt = ' '.join(words)
    else:
        prompt = IMAGE_PROMPT if picture else TEXT_PROMPT
    if not prompt.strip() or len(prompt) > 16000:
        raise ShooError('Enter a prompt of 1 to 16,000 characters.')
    try:
        result = _picture(args, prompt) if picture else _chat(args, prompt)
    except OverflowError:
        raise ShooError('The requested number is too large.') from None
    except TimeoutError:
        raise ShooError('Generation timed out. Check shoo status or increase --timeout.') from None
    if args.json:
        output(result)
    elif picture:
        print(result['path'])
    return 0
