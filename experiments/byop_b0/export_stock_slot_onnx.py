"""Export the stock mjlab G1 policy wrapped by ForeignNet as a slot-space ONNX (169 in -> 31 out), so the
MuJoCo test sim and the video script can run it on G1 directly (reference row for BYOP)."""
import sys, torch
from xembody.policies.foreign import ACTOR_DIM, LIN_VEL_DIM, ForeignNet, load_spec
net = ForeignNet(load_spec(sys.argv[1]), sys.argv[2]).eval()
torch.onnx.export(net, torch.zeros(1, ACTOR_DIM + LIN_VEL_DIM), sys.argv[3], input_names=["obs"], output_names=["actions"],
                  dynamo=False)
print("wrote", sys.argv[3])
