import ctypes
import time
import threading
import os
import sys
from datetime import datetime
import numpy as np
from collections import deque

try:
    import ttkbootstrap as ttk
    from ttkbootstrap.constants import *
    from ttkbootstrap.dialogs import Messagebox
    from tkinter import messagebox
except ImportError:
    print("Please install ttkbootstrap: pip install ttkbootstrap")
    exit(1)

try:
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
    from matplotlib.animation import FuncAnimation
    from matplotlib.figure import Figure
except ImportError:
    print("Please install matplotlib: pip install matplotlib")
    exit(1)

MAX_POINTS = 2000

class OscilloscopeApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Oscilloscope")
        self.root.geometry("1400x900")

        self.running = False
        self.data_lock = threading.Lock()

        self.time_data = deque(maxlen=MAX_POINTS)
        self.channel_data = {
            'CH1': deque(maxlen=MAX_POINTS),
            'CH2': deque(maxlen=MAX_POINTS),
            'CH3': deque(maxlen=MAX_POINTS),
            'CH4': deque(maxlen=MAX_POINTS),
        }

        self.channels_enabled = {
            'CH1': True,
            'CH2': True,
            'CH3': False,
            'CH4': False,
        }

        self.channel_settings = {
            'CH1': {'scale': '1V', 'coupling': 'DC'},
            'CH2': {'scale': '1V', 'coupling': 'DC'},
            'CH3': {'scale': '1V', 'coupling': 'DC'},
            'CH4': {'scale': '1V', 'coupling': 'DC'},
        }

        self.trigger_level = 0.0
        self.frame_count = 0
        self.dll_initialized = False
        self.device_connected = False

        self.root.after_idle(self.defer_init)

    def defer_init(self):
        self.create_gui()
        self.setup_plot()
        self.setup_dll()
        threading.Thread(target=self.generate_data, daemon=True).start()
        threading.Thread(target=self.connect_device, daemon=True).start()

    def create_gui(self):
        self.main_frame = ttk.Frame(self.root)
        self.main_frame.pack(fill='both', expand=True)

        self.toolbar = ttk.Frame(self.main_frame)
        self.toolbar.pack(fill='x', padx=5, pady=5)

        self.toggle_btn = ttk.Button(self.toolbar, text="▶ Run", command=self.toggle_run, bootstyle="success")
        self.toggle_btn.pack(side='left', padx=2)

        self.stop_btn = ttk.Button(self.toolbar, text="⏹ Stop", command=self.stop)
        self.stop_btn.pack(side='left', padx=2)

        ttk.Label(self.toolbar, text="Trigger Level:").pack(side='left', padx=(20, 2))
        self.trigger_level_var = ttk.DoubleVar(value=0.0)
        self.trigger_slider = ttk.Scale(self.toolbar, from_=-5, to=5, orient='horizontal', length=150,
                                        variable=self.trigger_level_var, command=self.update_trigger)
        self.trigger_slider.pack(side='left')

        self.status_label = ttk.Label(self.toolbar, text="● Disconnected", foreground="red")
        self.status_label.pack(side='right')

        self.control_panel = ttk.Labelframe(self.main_frame, text="Channel Settings")
        self.control_panel.pack(fill='x', padx=5, pady=5)
        for ch in ['CH1', 'CH2', 'CH3', 'CH4']:
            frame = ttk.Frame(self.control_panel)
            frame.pack(fill='x', padx=2, pady=2)
            chk = ttk.Checkbutton(frame, text=ch, variable=ttk.BooleanVar(value=self.channels_enabled[ch]),
                                  command=lambda ch=ch: self.toggle_channel(ch))
            chk.pack(side='left', padx=5)
            scale_var = ttk.StringVar(value=self.channel_settings[ch]['scale'])
            scale_cb = ttk.Combobox(frame, textvariable=scale_var, values=["1mV", "10mV", "100mV", "1V", "10V"], width=8)
            scale_cb.pack(side='left', padx=5)
            coupling_var = ttk.StringVar(value=self.channel_settings[ch]['coupling'])
            coupling_cb = ttk.Combobox(frame, textvariable=coupling_var, values=["DC", "AC", "GND"], width=5)
            coupling_cb.pack(side='left', padx=5)

        self.canvas_frame = ttk.Frame(self.main_frame)
        self.canvas_frame.pack(fill='both', expand=True)

        self.fig = Figure(figsize=(12, 6), dpi=80, facecolor='#1e1e1e')
        self.ax = self.fig.add_subplot(111)
        self.ax.set_facecolor('#1e1e1e')
        self.ax.tick_params(colors='white')
        for spine in self.ax.spines.values():
            spine.set_color('white')
        self.ax.set_xlabel('Time', color='white')
        self.ax.set_ylabel('Voltage', color='white')
        self.ax.grid(True, color='#444', linestyle='--', alpha=0.3)

        self.canvas = FigureCanvasTkAgg(self.fig, master=self.canvas_frame)
        self.canvas.draw()
        self.canvas.get_tk_widget().pack(fill='both', expand=True)

        self.lines = {
            ch: self.ax.plot([], [], label=ch, linewidth=1.2)[0]
            for ch in self.channel_data
        }

        self.trigger_line = self.ax.axhline(y=self.trigger_level, color='yellow', linestyle='--')

    def toggle_channel(self, ch):
        self.channels_enabled[ch] = not self.channels_enabled[ch]

    def setup_plot(self):
        self.canvas.draw()
        self.background = self.canvas.copy_from_bbox(self.fig.bbox)
        self.anim = FuncAnimation(self.fig, self.update_plot, interval=50, blit=True, cache_frame_data=False)

    def update_trigger(self, val):
        self.trigger_level = float(val)

    def toggle_run(self):
        self.running = not self.running
        self.toggle_btn.config(text="⏸ Pause" if self.running else "▶ Run",
                               bootstyle="warning" if self.running else "success")
        if self.running:
            self.status_label.config(text="● Running", foreground="green")
        else:
            self.status_label.config(text="● Paused", foreground="orange")

    def stop(self):
        self.running = False
        self.toggle_btn.config(text="▶ Run", bootstyle="success")
        self.status_label.config(text="● Stopped", foreground="red")
        with self.data_lock:
            self.time_data.clear()
            for ch in self.channel_data:
                self.channel_data[ch].clear()

    def generate_data(self):
        t = 0.0
        dt = 0.001
        while True:
            if self.running:
                with self.data_lock:
                    self.time_data.append(t)
                    self.channel_data['CH1'].append(2 * np.sin(2 * np.pi * 1000 * t) + 0.1 * np.random.randn())
                    self.channel_data['CH2'].append(1.5 * np.sign(np.sin(2 * np.pi * 500 * t)))
                    self.channel_data['CH3'].append(1.0 * (2 * (t * 200 % 1) - 1))
                    self.channel_data['CH4'].append(0.8 * (t * 300 % 1))
                t += dt
            time.sleep(0.001)

    def update_plot(self, frame):
        if not self.running or len(self.time_data) == 0:
            return []

        artists = []
        self.canvas.restore_region(self.background)

        with self.data_lock:
            t = np.array(self.time_data)
            for ch, line in self.lines.items():
                if self.channels_enabled[ch]:
                    y = np.array(self.channel_data[ch])
                    line.set_data(t, y)
                    line.set_alpha(1.0)
                    artists.append(line)
                else:
                    line.set_alpha(0)

        self.trigger_line.set_ydata([self.trigger_level, self.trigger_level])
        artists.append(self.trigger_line)

        if self.frame_count % 50 == 0:
            self.ax.set_xlim(t.min(), t.max())
            y_all = np.concatenate([np.array(self.channel_data[ch])
                                    for ch in self.channel_data if self.channels_enabled[ch]])
            if y_all.size > 0:
                y_min, y_max = np.min(y_all), np.max(y_all)
                margin = (y_max - y_min) * 0.1
                self.ax.set_ylim(y_min - margin, y_max + margin)
                self.canvas.draw()
                self.background = self.canvas.copy_from_bbox(self.fig.bbox)

        for artist in artists:
            self.ax.draw_artist(artist)
        self.canvas.blit(self.ax.bbox)

        self.frame_count += 1
        return artists

    def setup_dll(self):
        dll_path = "E:\\Debug"
        try:
            if hasattr(os, 'add_dll_directory'):
                os.add_dll_directory(dll_path)
            self.mdll = ctypes.WinDLL(os.path.join(dll_path, "vmmso.dll"))
            self.fInitDll = self.mdll.InitDll
            self.fInitDll.argtypes = [ctypes.c_uint, ctypes.c_uint]
            self.fInitDll.restype = ctypes.c_int
            self.fFinishDll = self.mdll.FinishDll
            self.fFinishDll.restype = ctypes.c_int
            print("DLL loaded")
        except Exception as e:
            print(f"DLL error: {e}")
            self.mdll = None

    def connect_device(self):
        if self.mdll is None:
            print("No DLL, demo mode")
            return
        try:
            if self.fInitDll(0, 0) == 1:
                self.dll_initialized = True
                self.device_connected = True
                self.status_label.config(text="● Connected", foreground="green")
                print("Device connected")
            else:
                print("Failed to init DLL")
        except Exception as e:
            print(f"Connection error: {e}")

    def cleanup(self):
        try:
            self.running = False
            if self.dll_initialized and hasattr(self, 'fFinishDll'):
                self.fFinishDll()
                print("DLL cleaned up")
        except Exception as e:
            print(f"Cleanup error: {e}")

def main():
    root = ttk.Window(themename="darkly")
    app = OscilloscopeApp(root)
    def on_close():
        app.cleanup()
        root.destroy()
    root.protocol("WM_DELETE_WINDOW", on_close)
    root.mainloop()

if __name__ == '__main__':
    main()