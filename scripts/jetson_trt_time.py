import argparse
import glob
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(os.environ.get("JETSON_ROOT", "."))
WARM_S, MIN_WARM = 15, 10
RUN_S, MIN_RUN = 60, 30
DEADLINES_FPS = (10, 15, 30)
GPU_SYS = "/sys/devices/platform/bus@0/17000000.gpu"
DEVFREQ = "/sys/class/devfreq/17000000.gpu"
INA = (glob.glob("/sys/bus/i2c/drivers/ina3221/1-0040/hwmon/hwmon*") or [""])[0]
BOARD = Path("/proc/device-tree/model").read_text().strip("\0\n ") if Path("/proc/device-tree/model").exists() else "Jetson AGX Orin"
if "Nano" in BOARD:
    RAILS = {1: "VDD_IN", 2: "VDD_CPU_GPU_CV", 3: "VDD_SOC"}
    TOTAL_RAILS = ("VDD_IN",)
else:
    RAILS = {1: "VDD_GPU_SOC", 2: "VDD_CPU_CV", 3: "VIN_SYS_5V0"}
    TOTAL_RAILS = tuple(RAILS.values())


def read(path):
    return Path(path).read_text().strip()


def rail_power_mw():
    return {name: int(read(f"{INA}/in{k}_input")) * int(read(f"{INA}/curr{k}_input")) / 1000 for k, name in RAILS.items()}


class PowerSampler(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        self.samples, self._stop_flag = [], threading.Event()

    def run(self):
        while not self._stop_flag.is_set():
            self.samples.append((time.perf_counter(), rail_power_mw()))
            time.sleep(0.05)

    def stop(self):
        self._stop_flag.set()
        self.join()
        return self.samples


def mean_power_w(samples):
    totals = [sum(p[n] for n in TOTAL_RAILS) / 1000 for _, p in samples]
    rails = {n: float(np.mean([p[n] for _, p in samples])) / 1000 for n in RAILS.values()}
    return float(np.mean(totals)), rails


def idle_baseline(seconds=8):
    s = PowerSampler()
    s.start()
    time.sleep(seconds)
    w, rails = mean_power_w(s.stop())
    return dict(w=round(w, 2), rails={k: round(v, 2) for k, v in rails.items()})


def gpu_idle_check(seconds=4, limit_permille=50):
    loads = []
    for _ in range(seconds * 5):
        loads.append(int(read(f"{GPU_SYS}/load")))
        time.sleep(0.2)
    assert max(loads) <= limit_permille, f"GPU not idle (load permille max {max(loads)}); latency would be wrong"


def max_temp_c():
    temps = []
    for f in glob.glob("/sys/class/thermal/thermal_zone*/temp"):
        try:
            temps.append(int(read(f)))
        except (OSError, TypeError, ValueError):
            pass
    return round(max(temps) / 1000, 1) if temps else None


def gpu_state():
    return dict(gpu_mhz=int(read(f"{DEVFREQ}/cur_freq")) // 10**6, gpu_max_mhz=int(read(f"{DEVFREQ}/max_freq")) // 10**6,
                temp_c=max_temp_c())


def nvpmodel():
    out = subprocess.run(["nvpmodel", "-q"], capture_output=True, text=True).stdout.split("\n")
    return [x for x in out if x.strip()][:2]


class TRTEngine(torch.nn.Module):
    def __init__(self, plan_path):
        super().__init__()
        sys.path.append("/usr/lib/python3.10/dist-packages")  # JetPack 6 TensorRT bindings, outside the venv
        import tensorrt as trt
        runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
        self.engine = runtime.deserialize_cuda_engine(Path(plan_path).read_bytes())
        self.ctx = self.engine.create_execution_context()
        names = [self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)]
        self.in_name = next(n for n in names if self.engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT)
        self.outs = {n: torch.empty(tuple(self.engine.get_tensor_shape(n)), dtype=torch.float32, device="cuda")
                     for n in sorted(n for n in names if n != self.in_name)}

    def forward(self, x):
        x = x.float().contiguous()
        self.ctx.set_tensor_address(self.in_name, x.data_ptr())
        for n, t in self.outs.items():
            self.ctx.set_tensor_address(n, t.data_ptr())
        assert self.ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        return tuple(self.outs.values())


def stream(fwd, imgs, warm_s, run_s, min_warm, min_run, idle_w):
    """Closed loop of single frames: warm-up, then the per-frame latency and module power of a steady-state window."""
    batches = [x[None] for x in imgs]
    lat, log, i = [], [], 0
    sampler = PowerSampler()
    with torch.inference_mode(), torch.amp.autocast("cuda"):
        t0 = time.perf_counter()
        while i < min_warm or time.perf_counter() - t0 < warm_s:
            fwd(batches[i % len(batches)])
            i += 1
        torch.cuda.synchronize()
        sampler.start()
        t_start = time.perf_counter()
        next_log = t_start
        while len(lat) < min_run or time.perf_counter() - t_start < run_s:
            x = batches[i % len(batches)]
            i += 1
            t = time.perf_counter()
            fwd(x)
            torch.cuda.synchronize()
            now = time.perf_counter()
            lat.append(1000 * (now - t))
            if now >= next_log:
                log.append(dict(t=round(now - t_start, 1), **gpu_state()))
                next_log = now + 5
        elapsed = time.perf_counter() - t_start
    a, half = np.array(lat), len(lat) // 2
    out = dict(n=len(lat), seconds=round(elapsed, 1), ms=round(float(np.median(a)), 2), mean=round(float(a.mean()), 2),
               p95=round(float(np.percentile(a, 95)), 2), p99=round(float(np.percentile(a, 99)), 2),
               max=round(float(a.max()), 2), fps=round(len(lat) / elapsed, 2),
               miss_pct={f"{d}fps": round(100 * float((a > 1000 / d).mean()), 1) for d in DEADLINES_FPS},
               ms_first_half=round(float(np.median(a[:half])), 2), ms_second_half=round(float(np.median(a[half:])), 2),
               gpu_mhz=int(np.median([x["gpu_mhz"] for x in log])), gpu_max_mhz=log[0]["gpu_max_mhz"],
               temp_start=log[0]["temp_c"], temp_end=log[-1]["temp_c"])
    samples = [x for x in sampler.stop() if x[0] >= t_start]
    w, rails = mean_power_w(samples)
    out["energy"] = dict(w=round(w, 2), rails={k: round(v, 2) for k, v in rails.items()}, n_samples=len(samples),
                         mj_frame=round(1000 * w * elapsed / len(lat), 1),
                         mj_frame_above_idle=round(1000 * (w - idle_w) * elapsed / len(lat), 1))
    return out


def main():
    p = argparse.ArgumentParser(description="Latency, frame rate, and energy of TensorRT engines on a Jetson (batch 1, single-frame stream). "
                                            "Appends one row per engine to $JETSON_ROOT/results/<tag>/rows.jsonl.")
    p.add_argument("--engines", required=True, help='JSON {"<task>|<label>": {"plan": ..., "inputs": ...}}, paths relative to $JETSON_ROOT')
    p.add_argument("--tag", required=True, help="results subfolder")
    p.add_argument("--models", nargs="*", help="only these labels")
    p.add_argument("--smoke", action="store_true", help="seconds-long windows, nothing written")
    a = p.parse_args()
    eng = json.loads((ROOT / a.engines).read_text())
    out = ROOT / "results" / a.tag
    out.mkdir(parents=True, exist_ok=True)
    warm_s, run_s, min_warm, min_run = (2, 5, 3, 5) if a.smoke else (WARM_S, RUN_S, MIN_WARM, MIN_RUN)
    for key, e in eng.items():
        task, label = key.split("|")
        if a.models and label not in a.models:
            continue
        time.sleep(1.5)
        gpu_idle_check()
        trt = TRTEngine(str(ROOT / e["plan"])).eval()
        imgs = [x.float().cuda() for x in torch.load(ROOT / e["inputs"])]
        torch.cuda.synchronize()
        idle = idle_baseline(3 if a.smoke else 8)
        row = dict(task=task, model=label, img_size=int(imgs[0].shape[-1]), variant="trt_encoder", tag=a.tag, plan=e["plan"],
                   idle=idle, start=gpu_state(), nvpmodel=nvpmodel(),
                   encoder_fp16=stream(trt, imgs, warm_s, run_s, min_warm, min_run, idle["w"]))
        print(json.dumps(dict(model=label, task=task, ms=row["encoder_fp16"]["ms"], fps=row["encoder_fp16"]["fps"],
                              mj=row["encoder_fp16"]["energy"]["mj_frame"])), flush=True)
        if not a.smoke:
            with (out / "rows.jsonl").open("a") as f:
                f.write(json.dumps(row) + "\n")
        del trt, imgs
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
