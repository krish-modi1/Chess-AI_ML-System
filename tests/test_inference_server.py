"""The inference server without a GPU."""
import threading

import common
import torch
from chessai.inference.inference_server import InferenceServer


def test_the_cpu_server_gives_every_worker_its_own_answers(tmp_path, network):
    path = tmp_path / "network.pth"
    torch.save({"model_state_dict": network.state_dict()}, path)
    planes = torch.from_numpy(common.np.load(common.GOLDEN / "board_planes.npz")["open_italian"])
    inputs, policies, values = (torch.zeros(2, 2, *shape).share_memory_() for shape in ((120, 8, 8), (4672,), (3,)))
    inputs[0, 0], inputs[1, 0], inputs[1, 1] = planes, planes.flip(2), planes.flip(1)
    server = InferenceServer(str(path), inputs, policies, values, batch_size=4, timeout=0.01, streams=2)
    replies = [server.register_worker(w) for w in range(2)]
    thread = threading.Thread(target=server.loop)
    thread.start()
    try:
        for worker, positions in ((0, 1), (1, 2)):
            server.input_queue.put((worker, positions))
        assert [q.get(timeout=60) for q in replies] == [(1,), (2,)]
    finally:
        server.input_queue.put("STOP")
        thread.join()
    with torch.no_grad():
        policy, value = network(torch.stack([inputs[0, 0], inputs[1, 0], inputs[1, 1]]))
    torch.testing.assert_close(torch.cat([policies[0, :1], policies[1]]), policy, rtol=0, atol=1e-4)
    torch.testing.assert_close(torch.cat([values[0, :1], values[1]]), value, rtol=0, atol=1e-4)
