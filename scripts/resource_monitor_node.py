#!/usr/bin/env python3
"""
resource_monitor_node: writes down, once a second, how busy the computer is, so that two runs can be compared
(for example the tag detector on the CPU against the GPU one, with the flight programs running).

Each period one row goes into a CSV file and the same numbers are published as JSON:

  whole computer   CPU in use (all cores and each core), CPU clock, GPU load and clock (Jetson), memory, swap,
                   temperatures, and the board's power draw where it can be read without root
  ~processes       CPU and memory of the programs named there, each summed over its processes
  top_cpu          the busiest programs of the period, whatever they are
  ~topics          messages per second, the longest gap between two messages, and for messages with a header
                   how old they are on arrival (now - header.stamp)

Publishes
  ~status   std_msgs/String   the row as JSON

Parameters
  ~period     (float, s)   time between rows                                   default 1.0
  ~out_dir    (string)     folder for the CSV files                            default ~/resource_log
  ~label      (string)     put into the file name, e.g. "gpu" or "cpu"         default ""
  ~processes  (string)     comma separated; a program counts if this text is in its command line
                           default "tag_detector_node,realsense2_camera,mavros_node,px4_realsense_bridge"
  ~top        (int)        how many of the busiest programs to list            default 3
  ~topics     (string)     comma separated topic names. Not image topics: every message is received here.
                           default "/camera/odom/sample,/mavros/odometry/out,/t265_apriltag/detections"

CPU of a program: 100 = one core fully used. When the node stops it writes the mean and the largest value of
every column into <file>_summary.txt and into its log.
"""
import csv
import glob
import json
import os
import struct
import threading
import time

import rospy
from std_msgs.msg import String

TICK = float(os.sysconf("SC_CLK_TCK"))
PAGE = os.sysconf("SC_PAGE_SIZE")
GPU_LOAD = ("/sys/devices/gpu.0/load", "/sys/devices/platform/gpu.0/load")          # Jetson: 0..1000
GPU_CLOCK = "/sys/class/devfreq/*/cur_freq"
POWER = "/sys/bus/i2c/drivers/ina3221/*/hwmon/hwmon*"


def read(path):
    try:
        with open(path) as f:
            return f.read()
    except (OSError, IOError):
        return None


def number(path, scale=1.0):
    try:
        return float(read(path)) * scale
    except (TypeError, ValueError):
        return None


def cpu_times():
    """{"cpu": (busy, all), "cpu0": ...} in clock ticks since boot."""
    out = {}
    for line in (read("/proc/stat") or "").splitlines():
        if not line.startswith("cpu"):
            break
        part = line.split()
        v = [int(x) for x in part[1:9]]
        out[part[0]] = (sum(v) - v[3] - v[4], sum(v))      # idle and waiting for the disk are not busy
    return out


def short_name(command):
    """A readable name for a command line: the program, or the script a Python runs."""
    words = command.split()
    if not words:
        return "?"
    name = os.path.basename(words[0])
    if name.startswith("python") and len(words) > 1:
        name = os.path.basename(next((w for w in words[1:] if not w.startswith("-")), name))
    ros_name = next((w[8:] for w in words if w.startswith("__name:=")), "")
    return name + (":" + ros_name if ros_name and ros_name not in name else "")


class Processes:
    """CPU time and memory of every process, from /proc."""

    def __init__(self):
        self.commands = {}        # (pid, start time) -> command line

    def now(self):
        """{(pid, start): (cpu ticks, bytes, command line)}"""
        out = {}
        for d in glob.glob("/proc/[0-9]*"):
            stat = read(d + "/stat")
            if not stat:
                continue
            try:
                rest = stat[stat.rindex(")") + 2:].split()
                key = (int(d[6:]), rest[19])
                if key not in self.commands:
                    line = (read(d + "/cmdline") or "").replace("\0", " ").strip()
                    self.commands[key] = line or stat[stat.index("(") + 1:stat.rindex(")")]
                out[key] = (int(rest[11]) + int(rest[12]), int(rest[21]) * PAGE, self.commands[key])
            except (ValueError, IndexError):
                continue
        self.commands = {k: v for k, v in self.commands.items() if k in out}
        return out


class Topic:
    """Counts the messages of one topic without unpacking them."""

    def __init__(self, name):
        self.name, self.lock = name, threading.Lock()
        self.count, self.last, self.gap, self.ages, self.header = 0, None, 0.0, [], None
        self.sub = rospy.Subscriber(name, rospy.AnyMsg, self.on_message, queue_size=500)

    def on_message(self, msg):
        now, wall = time.monotonic(), rospy.get_time()
        if self.header is None:   # does the message begin with a std_msgs/Header?
            text = [l.split("#")[0].strip() for l in msg._connection_header.get("message_definition", "").splitlines()]
            first = next((l for l in text if l), "")
            self.header = first.split()[:1] in (["Header"], ["std_msgs/Header"])
        with self.lock:
            self.count += 1
            if self.last is not None:
                self.gap = max(self.gap, now - self.last)
            self.last = now
            if self.header and len(msg._buff) >= 12:
                secs, nsecs = struct.unpack_from("<II", msg._buff, 4)
                if secs:
                    self.ages.append(wall - secs - nsecs * 1e-9)

    def take(self, seconds):
        """(messages per second, longest gap [ms], median age [ms], oldest [ms]) since the last call."""
        with self.lock:
            count, gap, ages = self.count, self.gap, sorted(self.ages)
            self.count, self.gap, self.ages = 0, 0.0, []
        ms = lambda v: round(1000 * v, 1)
        return (round(count / seconds, 2), ms(gap) if count > 1 else None,
                ms(ages[len(ages) // 2]) if ages else None, ms(ages[-1]) if ages else None)


def column(text):
    return "".join(c if c.isalnum() else "_" for c in text).strip("_")


class Monitor:
    def __init__(self):
        self.period = max(0.2, float(rospy.get_param("~period", 1.0)))
        self.top = int(rospy.get_param("~top", 3))
        split = lambda v: [x.strip() for x in str(v).split(",") if x.strip()]
        self.watched = split(rospy.get_param(
            "~processes", "tag_detector_node,realsense2_camera,mavros_node,px4_realsense_bridge"))
        self.topics = [Topic(n) for n in split(rospy.get_param(
            "~topics", "/camera/odom/sample,/mavros/odometry/out,/t265_apriltag/detections"))]
        folder = os.path.expanduser(rospy.get_param("~out_dir", "~/resource_log"))
        os.makedirs(folder, exist_ok=True)
        label = column(str(rospy.get_param("~label", "")))
        self.path = os.path.join(folder, "resources_%s%s.csv" % (time.strftime("%Y%m%d_%H%M%S"),
                                                                    "_" + label if label else ""))
        self.gpu_load = next((p for p in GPU_LOAD if number(p) is not None), None)
        self.gpu_clock = next((p for p in sorted(glob.glob(GPU_CLOCK)) if "ga10b" in p or "gpu" in p or "gp10b" in p
                               or "gv11b" in p), None)
        self.zones = [(read(z + "/type").strip().replace("-therm", ""), z + "/temp")
                      for z in sorted(glob.glob("/sys/devices/virtual/thermal/thermal_zone*")) if read(z + "/type")]
        self.rails = [(h, i) for h in glob.glob(POWER) for i in (1, 2, 3)
                      if number("%s/in%d_input" % (h, i)) is not None and number("%s/curr%d_input" % (h, i)) is not None]
        self.processes = Processes()
        self.pub = rospy.Publisher("~status", String, queue_size=5)
        self.rows, self.file, self.writer = [], None, None
        rospy.loginfo("resource_monitor: one row every %.1f s into %s; GPU load %s, power %s",
                      self.period, self.path, "read" if self.gpu_load else "NOT available on this computer",
                      "read" if self.rails else "not readable without root, left out")

    def sample(self, cpu0, proc0, t0, gpu):
        """One row from the readings at the start of the period (cpu0, proc0, t0) and the GPU loads during it."""
        cpu1, proc1, t1 = cpu_times(), self.processes.now(), time.monotonic()
        seconds = t1 - t0
        row = {"time": round(time.time(), 2), "seconds": round(seconds, 2)}
        share = lambda k: 100.0 * (cpu1[k][0] - cpu0[k][0]) / max(1, cpu1[k][1] - cpu0[k][1])
        cores = sorted((k for k in cpu1 if k != "cpu" and k in cpu0), key=lambda k: int(k[3:]))
        row["cpu_all_percent"] = round(share("cpu"), 1)
        row["cpu_cores_busy"] = round(sum(share(k) for k in cores) / 100, 2)
        for k in cores:
            row[k + "_percent"] = round(share(k), 1)
        clocks = [number("/sys/devices/system/cpu/%s/cpufreq/scaling_cur_freq" % k, 1e-3) for k in cores]
        clocks = [c for c in clocks if c is not None]
        if clocks:
            row["cpu_clock_min_mhz"], row["cpu_clock_max_mhz"] = round(min(clocks)), round(max(clocks))
        if gpu:
            row["gpu_percent"], row["gpu_percent_max"] = round(sum(gpu) / len(gpu), 1), round(max(gpu), 1)
        if self.gpu_clock:
            row["gpu_clock_mhz"] = round(number(self.gpu_clock, 1e-6) or 0)
        mem = {l.split(":")[0]: int(l.split()[1]) / 1024.0 for l in (read("/proc/meminfo") or "").splitlines()}
        row["ram_used_mb"] = round(mem.get("MemTotal", 0) - mem.get("MemAvailable", 0))
        row["ram_available_mb"] = round(mem.get("MemAvailable", 0))
        row["swap_used_mb"] = round(mem.get("SwapTotal", 0) - mem.get("SwapFree", 0))
        for name, path in self.zones:
            value = number(path, 1e-3)
            if value is not None and value > -100:       # absent sensors read -256
                row["temp_%s_c" % column(name)] = round(value, 1)
        if self.rails:
            row["power_mw"] = round(sum(number("%s/in%d_input" % r) * number("%s/curr%d_input" % r) / 1000.0
                                        for r in self.rails))
        used = {k: (100.0 * (v[0] - proc0[k][0]) / TICK / seconds, v[1], v[2]) for k, v in proc1.items() if k in proc0}
        for text in self.watched:
            mine = [v for v in used.values() if text in v[2] and "resource_monitor_node" not in v[2]]
            row["%s_cpu" % column(text)] = round(sum(v[0] for v in mine), 1)
            row["%s_mb" % column(text)] = round(sum(v[1] for v in mine) / 2.0 ** 20)
        me = [v for k, v in used.items() if k[0] == os.getpid()]
        row["this_monitor_cpu"] = round(me[0][0], 1) if me else None
        busiest = sorted(used.values(), key=lambda v: -v[0])[:self.top]
        row["top_cpu"] = "; ".join("%s %.0f" % (short_name(v[2]), v[0]) for v in busiest)
        for topic in self.topics:
            rate, gap, age, oldest = topic.take(seconds)
            name = column(topic.name)
            row[name + "_hz"], row[name + "_gap_ms"] = rate, gap
            if topic.header is not False:     # None: nothing received yet, keep the columns
                row[name + "_age_ms"], row[name + "_age_max_ms"] = age, oldest
        return row, cpu1, proc1, t1

    def write(self, row):
        if self.writer is None:
            self.file = open(self.path, "w", newline="")
            self.writer = csv.DictWriter(self.file, fieldnames=list(row), extrasaction="ignore", restval="")
            self.writer.writeheader()
        self.writer.writerow({k: "" if v is None else v for k, v in row.items()})
        self.file.flush()
        self.rows.append(row)
        self.pub.publish(String(data=json.dumps(row)))

    def run(self):
        cpu, proc, t = cpu_times(), self.processes.now(), time.monotonic()
        for topic in self.topics:
            topic.take(1.0)
        first = True
        while not rospy.is_shutdown():
            gpu, end = [], t + self.period
            while time.monotonic() < end and not rospy.is_shutdown():
                if self.gpu_load:
                    value = number(self.gpu_load, 0.1)
                    if value is not None:
                        gpu.append(value)
                time.sleep(min(0.1, max(0.0, end - time.monotonic())))
            row, cpu, proc, t = self.sample(cpu, proc, t, gpu)
            if first:
                first = False
                if any(topic.header is None for topic in self.topics):
                    rospy.logwarn("resource_monitor: no message yet on %s", ", ".join(
                        topic.name for topic in self.topics if topic.header is None))
            self.write(row)

    def summary(self):
        if not self.rows:
            return
        lines = ["%d rows, %.0f s, %s" % (len(self.rows), sum(r["seconds"] for r in self.rows), self.path),
                 "%-40s %10s %10s" % ("", "mean", "largest")]
        for key in self.rows[0]:
            values = [r[key] for r in self.rows if isinstance(r.get(key), (int, float))]
            if key in ("time", "seconds") or not values:
                continue
            lines.append("%-40s %10.1f %10.1f" % (key, sum(values) / len(values), max(values)))
        text = "\n".join(lines)
        with open(self.path[:-4] + "_summary.txt", "w") as f:
            f.write(text + "\n")
        print(text)
        if self.file:
            self.file.close()


def main():
    rospy.init_node("resource_monitor")
    monitor = Monitor()
    try:
        monitor.run()
    finally:
        monitor.summary()


if __name__ == "__main__":
    main()
