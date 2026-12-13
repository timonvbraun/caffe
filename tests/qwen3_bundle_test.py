"""Small native bundle ingestion regression fixtures; no external acceptance inputs."""
import hashlib
import json
import pathlib
import struct
import subprocess
import sys
import tempfile

from qwen3_converter_test import canonical_json, expected_shapes


def fixture(root, vocab=7):
    config = dict(architectures=['Qwen3ForCausalLM'], attention_bias=False,
                  attention_dropout=0.0, bos_token_id=1, eos_token_id=2,
                  head_dim=2, hidden_act='silu', hidden_size=4,
                  initializer_range=0.02, intermediate_size=6,
                  max_position_embeddings=64, max_window_layers=2,
                  model_type='qwen3', num_attention_heads=4,
                  num_hidden_layers=2, num_key_value_heads=2,
                  rms_norm_eps=1e-6, rope_scaling=None, rope_theta=10000,
                  sliding_window=None, tie_word_embeddings=True,
                  torch_dtype='bfloat16', transformers_version='4.51.0',
                  use_cache=True, use_sliding_window=False, vocab_size=vocab)
    shapes = expected_shapes(config)
    header, payload = {}, bytearray()
    for name, shape in sorted(shapes.items()):
        count = 1
        for dim in shape:
            count *= dim
        begin = len(payload)
        payload.extend(b''.join(struct.pack('<H', 0x3f80 + i % 128)
                                for i in range(count)))
        header[name] = dict(dtype='BF16', shape=shape,
                            data_offsets=[begin, len(payload)])
    encoded = canonical_json(header)
    shard = 'weights-00001-of-00001.safetensors'
    (root / shard).write_bytes(struct.pack('<Q', len(encoded)) + encoded + payload)
    (root / 'model.json').write_bytes(canonical_json(dict(
        architecture='Qwen3ForCausalLM', config=config, schema_version=1)))
    (root / 'weights.index.json').write_bytes(canonical_json(dict(
        metadata=dict(total_size=len(payload)), weight_map=dict.fromkeys(shapes, shard))))
    manifest = dict(aliases=[], transforms=[], schema_version=1,
                    converter=dict(name='caffe-qwen3-converter', version=1),
                    source=dict(config=dict(sha256='0' * 64, size=1),
                                weights=dict(sha256='1' * 64, size=2),
                                declared_repository='fixture', declared_revision='fixture',
                                identity_verification='caller-provided-weight-sha256'),
                    tensors=[dict(name=n, shape=s, dtype='BF16', layout='row-major',
                                  transform='identity') for n, s in sorted(shapes.items())])
    refresh(root, manifest)
    return manifest


def refresh(root, manifest):
    manifest['outputs'] = [dict(name=p.name, size=p.stat().st_size,
                                sha256=hashlib.sha256(p.read_bytes()).hexdigest())
                           for p in sorted(root.iterdir()) if p.name != 'manifest.json']
    (root / 'manifest.json').write_bytes(canonical_json(manifest))


def reject(root, label):
    result = subprocess.run([sys.argv[1], str(root), '--open-only'])
    assert result.returncode == 10, label + ' was accepted at open'


def edit_shard(root, change):
    path = next(root.glob('*.safetensors'))
    raw = path.read_bytes()
    size = struct.unpack_from('<Q', raw)[0]
    header = json.loads(raw[8:8 + size])
    payload = bytearray(raw[8 + size:])
    change(header, payload)
    encoded = canonical_json(header)
    path.write_bytes(struct.pack('<Q', len(encoded)) + encoded + payload)


def split_shard(root, manifest):
    path = next(root.glob('*.safetensors'))
    raw = path.read_bytes()
    size = struct.unpack_from('<Q', raw)[0]
    header, payload = json.loads(raw[8:8 + size]), raw[8 + size:]
    mapping = {}
    path.unlink()
    for index, names in enumerate((['lm_head.weight'], [n for n in header if n != 'lm_head.weight']), 1):
        name = f'weights-{index:05}-of-00002.safetensors'
        output, data = {}, bytearray()
        for tensor in names:
            descriptor = dict(header[tensor])
            begin, end = descriptor['data_offsets']
            offset = len(data)
            data.extend(payload[begin:end])
            descriptor['data_offsets'] = [offset, len(data)]
            output[tensor] = descriptor
            mapping[tensor] = name
        encoded = canonical_json(output)
        (root / name).write_bytes(struct.pack('<Q', len(encoded)) + encoded + data)
    index_path = root / 'weights.index.json'
    index = json.loads(index_path.read_bytes())
    index['weight_map'] = mapping
    index_path.write_bytes(canonical_json(index))
    refresh(root, manifest)


if __name__ == '__main__':
    with tempfile.TemporaryDirectory(dir=pathlib.Path.cwd(), prefix='qwen3-test-') as tmp:
        root = pathlib.Path(tmp)
        fixture(root)
        subprocess.run([sys.argv[1], str(root)], check=True)
        model = json.loads((root / 'model.json').read_bytes())
        model['config']['hidden_act'] = 'gelu'
        (root / 'model.json').write_bytes(canonical_json(model))
        manifest = json.loads((root / 'manifest.json').read_bytes())
        refresh(root, manifest)
        reject(root, 'unsupported GELU')
        manifest = fixture(root)
        edit_shard(root, lambda h, p: h['model.layers.0.self_attn.q_proj.weight'].update(shape=[4, 8]))
        refresh(root, manifest)
        reject(root, 'wrong projection shape with equal element count')
        fixture(root)
        path = root / 'model.json'
        path.write_bytes(path.read_bytes() + b' ')
        reject(root, 'unhashed model edit')
        manifest = fixture(root)
        manifest['aliases'] = [{'name': 'lm_head.weight', 'target': 'model.embed_tokens.weight'}]
        refresh(root, manifest)
        reject(root, 'unsupported manifest alias')
        manifest = fixture(root)
        def unequal(header, payload):
            offset = header['lm_head.weight']['data_offsets'][1] - 1
            payload[offset] ^= 1
        edit_shard(root, unequal)
        refresh(root, manifest)
        reject(root, 'unequal tied payload with valid hash')

    # Refactor/regression coverage for strict schema/type checks, not just the
    # initial red cases. Each case starts from a fresh valid bundle.
    config_cases = dict(architectures=['Other'], attention_bias=True,
                        attention_dropout=0.1, bos_token_id=7, eos_token_id=-1,
                        head_dim=0, hidden_size=True, initializer_range=0,
                        intermediate_size=-1, max_position_embeddings=0,
                        max_window_layers=1, model_type='qwen2',
                        num_attention_heads=3, num_hidden_layers=1000000,
                        num_key_value_heads=0, rms_norm_eps='1e-6',
                        rope_scaling={}, rope_theta=0, sliding_window=4,
                        tie_word_embeddings=False, torch_dtype='float16',
                        transformers_version='', use_cache=False,
                        use_sliding_window=True, vocab_size=0, unknown=1)
    for field, value in config_cases.items():
        with tempfile.TemporaryDirectory(dir=pathlib.Path.cwd(), prefix='qwen3-test-') as tmp:
            root = pathlib.Path(tmp)
            manifest = fixture(root)
            model = json.loads((root / 'model.json').read_bytes())
            model['config'][field] = value
            (root / 'model.json').write_bytes(canonical_json(model))
            refresh(root, manifest)
            reject(root, 'config ' + field)

    manifest_cases = [
        ('schema', lambda m: m.update(schema_version=2)),
        ('converter', lambda m: m['converter'].update(version=2)),
        ('transforms', lambda m: m.update(transforms=['transpose'])),
        ('duplicate tensor', lambda m: m['tensors'].__setitem__(1, m['tensors'][0])),
        ('descriptor shape', lambda m: m['tensors'][0].update(shape=[28])),
        ('descriptor dtype', lambda m: m['tensors'][0].update(dtype='F16')),
        ('layout', lambda m: m['tensors'][0].update(layout='column-major')),
        ('transform', lambda m: m['tensors'][0].update(transform='transpose')),
        ('missing output', lambda m: m['outputs'].pop()),
        ('duplicate output', lambda m: m['outputs'].__setitem__(1, m['outputs'][0])),
        ('output size', lambda m: m['outputs'][0].update(size=1)),
        ('output hash', lambda m: m['outputs'][0].update(sha256='0' * 64)),
        ('unknown field', lambda m: m.update(unknown=0)),
    ]
    for label, change in manifest_cases:
        with tempfile.TemporaryDirectory(dir=pathlib.Path.cwd(), prefix='qwen3-test-') as tmp:
            root = pathlib.Path(tmp)
            manifest = fixture(root)
            change(manifest)
            (root / 'manifest.json').write_bytes(canonical_json(manifest))
            reject(root, label)

    for size in (0, 1, 55, 56, 63, 64, 65, 65535, 65536, 65537, 131071, 131072, 131073):
        actual = subprocess.check_output([sys.argv[1], '--sha256', str(size)]).decode().strip()
        assert actual == hashlib.sha256(bytes(i % 251 for i in range(size))).hexdigest(), size

    index_cases = [
        ('wrong total_size', lambda i: i['metadata'].update(total_size=0)),
        ('missing name', lambda i: i['weight_map'].pop('lm_head.weight')),
        ('extra name', lambda i: i['weight_map'].update(extra='weights-00001-of-00001.safetensors')),
        ('missing shard', lambda i: i['weight_map'].update({'lm_head.weight': 'absent.safetensors'})),
        ('parent traversal', lambda i: i['weight_map'].update({'lm_head.weight': '../weights.safetensors'})),
        ('absolute path', lambda i: i['weight_map'].update({'lm_head.weight': '/weights.safetensors'})),
        ('NUL filename', lambda i: i['weight_map'].update({'lm_head.weight': 'x\0.safetensors'})),
    ]
    for label, change in index_cases:
        with tempfile.TemporaryDirectory(dir=pathlib.Path.cwd(), prefix='qwen3-test-') as tmp:
            root = pathlib.Path(tmp)
            manifest = fixture(root)
            path = root / 'weights.index.json'
            index = json.loads(path.read_bytes())
            change(index)
            path.write_bytes(canonical_json(index))
            refresh(root, manifest)
            reject(root, label)

    shard_cases = [
        ('F16 same-width payload', lambda h, p: h['model.norm.weight'].update(dtype='F16')),
        ('unknown tensor', lambda h, p: h.update(extra=h.pop('model.norm.weight'))),
        ('overlap', lambda h, p: h['model.norm.weight'].update(data_offsets=[0, 8])),
        ('unhashed payload', lambda h, p: p.__setitem__(-1, p[-1] ^ 1)),
    ]
    for label, change in shard_cases:
        with tempfile.TemporaryDirectory(dir=pathlib.Path.cwd(), prefix='qwen3-test-') as tmp:
            root = pathlib.Path(tmp)
            manifest = fixture(root)
            edit_shard(root, change)
            if label != 'unhashed payload':
                refresh(root, manifest)
            reject(root, label)

    for filename in ('model.json', 'weights.index.json', 'manifest.json'):
        with tempfile.TemporaryDirectory(dir=pathlib.Path.cwd(), prefix='qwen3-test-') as tmp:
            root = pathlib.Path(tmp)
            manifest = fixture(root)
            path = root / filename
            value = json.loads(path.read_bytes())
            key = next(iter(value))
            encoded = canonical_json(value)
            path.write_bytes(b'{' + json.dumps(key).encode() + b':' +
                             json.dumps(value[key]).encode() + b',' + encoded[1:])
            if filename != 'manifest.json':
                refresh(root, manifest)
            reject(root, 'duplicate JSON member in ' + filename)

    for filename in ('model.json', 'weights.index.json', 'manifest.json',
                     'weights-00001-of-00001.safetensors'):
        with tempfile.TemporaryDirectory(dir=pathlib.Path.cwd(), prefix='qwen3-test-') as tmp:
            root = pathlib.Path(tmp)
            fixture(root)
            path = root / filename
            original = root / (filename + '.original')
            path.rename(original)
            path.symlink_to(original.name)
            reject(root, 'symlink ' + filename)

    with tempfile.TemporaryDirectory(dir=pathlib.Path.cwd(), prefix='qwen3-test-') as tmp:
        root = pathlib.Path(tmp)
        manifest = fixture(root, vocab=9000)  # Tied payload spans comparison/hash chunks.
        split_shard(root, manifest)
        subprocess.run([sys.argv[1], str(root)], check=True)
        shard = root / 'weights-00001-of-00002.safetensors'
        data = bytearray(shard.read_bytes())
        data[-1] ^= 1
        shard.write_bytes(data)
        refresh(root, manifest)
        reject(root, 'unequal cross-shard tie beyond first chunk')
    print('Qwen3 native bundle regression cases passed')
