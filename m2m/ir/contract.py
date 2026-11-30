"""Source IR for calls to explicitly authorized numerical contracts."""
from xdsl.dialects.builtin import StringAttr, TensorType
from xdsl.ir import Dialect
from xdsl.irdl import IRDLOperation, attr_def, irdl_op_definition, operand_def, opt_operand_def, result_def


@irdl_op_definition
class ContractTileOp(IRDLOperation):
    name = "m2m_contract.tile"
    lhs = operand_def(TensorType)
    rhs = operand_def(TensorType)
    seed = opt_operand_def(TensorType)
    output = result_def(TensorType)
    unit = attr_def(StringAttr)
    mapping = attr_def(StringAttr)
    design_sha256 = attr_def(StringAttr)
    contract_sha256 = attr_def(StringAttr)


Contract = Dialect("m2m_contract", [ContractTileOp], [])
