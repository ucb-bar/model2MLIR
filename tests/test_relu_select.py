"""ReLU stays a target-independent ordered select for every supported dtype."""
import pytest
import torch
import m2m


@pytest.mark.parametrize('dtype', [torch.bfloat16, torch.float32, torch.float16, torch.int32])
def test_relu_select(dtype):
    x = torch.arange(-8, 8).reshape(4, 4).to(dtype)
    result = m2m.convert(torch.nn.ReLU(), (x,), backend='fx_importer',
                         level='linalg-on-tensors', capture_trace=True)
    assert result.ok, result.diagnostics
    result.module.verify()
    generic, = [op for op in result.module.walk() if op.name == 'linalg.generic']
    assert all(not key.startswith('merlin.') for op in result.module.walk() for key in op.attributes)
    body = tuple(generic.regions[0].block.ops)
    names = [op.name for op in body]
    assert ('arith.cmpi' if dtype == torch.int32 else 'arith.cmpf') in names
    assert 'arith.select' in names and 'arith.maximumf' not in names
    compare, = [op for op in body if op.name in {'arith.cmpf', 'arith.cmpi'}]
    assert compare.properties['predicate'].value.data == (2 if dtype == torch.int32 else 4)
    select, = [op for op in body if op.name == 'arith.select']
    assert tuple(select.operands) == (compare.results[0], compare.operands[1], generic.regions[0].block.args[0])
    assert result.capture_trace['status'] == 'complete'
