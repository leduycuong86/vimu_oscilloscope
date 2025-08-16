# view.py
import tkinter as tk
import ttkbootstrap as ttk
from ttkbootstrap.constants import *
from ttkbootstrap.dialogs import Messagebox
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.animation import FuncAnimation
from matplotlib.figure import Figure
import numpy as np
from model import *
from controller import OscilloscopeController


class OscilloscopeView:
    def __init__(self, root, controller: OscilloscopeController):
        self.root = root
        self.controller = controller
        self.controller.set_view(self)
        self.controller.model.add_observer(self._on_model_changed)

        self.setup_styles()
        self.create_layout()
        self.create_widgets()
        self.setup_plot()
        self.start_plot_animation()

    def setup_styles(self):
        self.style = ttk.Style()
        self.style.configure('Toolbar.TButton', font=('Arial', 11), padding=6)
        self.style.configure('Toolbar.TLabelframe.Label', font=('Arial', 10, 'bold'))
        self.style.configure('Toolbar.TLabelframe', padding=8)

    def create_layout(self):
        self.main_frame = ttk.Frame(self.root)
        self.main_frame.pack(fill='both', expand=True, padx=2, pady=2)

        self.toolbar_frame = ttk.Frame(self.main_frame, height=100)
        self.toolbar_frame.pack(fill='x', pady=(0, 2))
        self.toolbar_frame.pack_propagate(False)

        self.content_frame = ttk.Frame(self.main_frame)
        self.content_frame.pack(fill='both', expand=True)

        self.plot_frame = ttk.Frame(self.content_frame)
        self.plot_frame.pack(side='left', fill='both', expand=True, padx=(0, 2))

        self.control_frame = ttk.Frame(self.content_frame, width=300)
        self.control_frame.pack(side='right', fill='y')
        self.control_frame.pack_propagate(False)

        self.status_frame = ttk.Frame(self.main_frame, height=100)
        self.status_frame.pack(fill='x', side='bottom', pady=(2, 0))
        self.status_frame.pack_propagate(False)

    def create_widgets(self):
        self.create_toolbar()
        self.create_control_panel()
        self.create_status_bar()

    def create_toolbar(self):
        file_frame = ttk.LabelFrame(self.toolbar_frame, text="File", style='Toolbar.TLabelframe')
        file_frame.pack(side='left', padx=2)
        ttk.Button(file_frame, text="📁 Open", style='Toolbar.TButton').pack(side='left', padx=3)
        ttk.Button(file_frame, text="💾 Save", style='Toolbar.TButton', command=self.on_save_file).pack(side='left',
                                                                                                       padx=3)

        control_frame = ttk.LabelFrame(self.toolbar_frame, text="Control", style='Toolbar.TLabelframe')
        control_frame.pack(side='left', padx=2)
        self.run_btn = ttk.Button(control_frame, text="▶ Run", style='Toolbar.TButton',
                                  command=self.on_run_clicked, bootstyle='success')
        self.run_btn.pack(side='left', padx=3)
        ttk.Button(control_frame, text="⏸ Pause", style='Toolbar.TButton', command=self.on_pause_clicked).pack(
            side='left', padx=3)
        ttk.Button(control_frame, text="⏹ Stop", style='Toolbar.TButton', command=self.on_stop_clicked).pack(
            side='left', padx=3)

        # Thêm Debug button
        self.debug_btn = ttk.Button(control_frame, text="🐛 Debug", style='Toolbar.TButton',
                                    command=self.on_debug_clicked, bootstyle='info')
        self.debug_btn.pack(side='left', padx=3)

        measure_frame = ttk.LabelFrame(self.toolbar_frame, text="Measure", style='Toolbar.TLabelframe')
        measure_frame.pack(side='left', padx=2)
        ttk.Button(measure_frame, text="📏 Cursor", style='Toolbar.TButton').pack(side='left', padx=3)
        ttk.Button(measure_frame, text="📊 Auto", style='Toolbar.TButton', command=self.on_auto_measure_clicked).pack(
            side='left', padx=3)

        acq_frame = ttk.LabelFrame(self.toolbar_frame, text="Acquire", style='Toolbar.TLabelframe')
        acq_frame.pack(side='left', padx=2)
        self.acq_mode_var = ttk.StringVar(value=AcquisitionMode.AUTO_SAMPLE.value)
        ttk.Combobox(acq_frame, textvariable=self.acq_mode_var, width=12,
                     values=[mode.value for mode in AcquisitionMode], state="readonly").pack(side='left', padx=3,
                                                                                             pady=2)

        status_frame = ttk.Frame(self.toolbar_frame)
        status_frame.pack(side='right', padx=10)

        # Thêm debug status và connection status
        status_content = ttk.Frame(status_frame)
        status_content.pack(pady=5)

        self.connection_label = ttk.Label(status_content, text="● Disconnected", foreground='red',
                                          font=('Arial', 11, 'bold'))
        self.connection_label.pack()

        self.debug_status_label = ttk.Label(status_content, text="🐛 Debug: OFF", foreground='gray', font=('Arial', 10))
        self.debug_status_label.pack()

    def create_control_panel(self):
        self.create_channel_controls()
        self.create_time_controls()
        self.create_trigger_controls()

    def create_channel_controls(self):
        ch_header = ttk.LabelFrame(self.control_frame, text="Channel Control", padding=10)
        ch_header.pack(fill='x', padx=5, pady=5)
        self.channel_widgets = {}

        for ch_name, ch_config in self.controller.model.channels.items():
            ch_frame = ttk.LabelFrame(ch_header, text=ch_name, padding=5)
            ch_frame.pack(fill='x', pady=2)

            top_row = ttk.Frame(ch_frame)
            top_row.pack(fill='x')

            enable_var = ttk.BooleanVar(value=ch_config.enabled)
            enable_cb = ttk.Checkbutton(top_row, variable=enable_var,
                                        command=lambda ch=ch_name, var=enable_var:
                                        self.on_channel_enabled_changed(ch, var.get()))
            enable_cb.pack(side='left')

            color_label = ttk.Label(top_row, text="●", foreground=ch_config.color, font=('Arial', 12, 'bold'))
            color_label.pack(side='left', padx=(2, 5))

            scale_var = ttk.StringVar(value=ch_config.scale)
            scale_combo = ttk.Combobox(top_row, textvariable=scale_var, width=8,
                                       values=["1mV", "2mV", "5mV", "10mV", "20mV", "50mV", "100mV", "200mV", "500mV",
                                               "1V", "2V", "5V"],
                                       state="readonly")
            scale_combo.pack(side='right')
            scale_combo.bind("<<ComboboxSelected>>",
                             lambda e, ch=ch_name, var=scale_var: self.on_channel_scale_changed(ch, var.get()))

            bottom_row = ttk.Frame(ch_frame)
            bottom_row.pack(fill='x', pady=(5, 0))

            coupling_var = ttk.StringVar(value=ch_config.coupling.value)
            coupling_combo = ttk.Combobox(bottom_row, textvariable=coupling_var, width=6,
                                          values=[coupling.value for coupling in ChannelCoupling],
                                          state="readonly")
            coupling_combo.pack(side='right')
            coupling_combo.bind("<<ComboboxSelected>>",
                                lambda e, ch=ch_name, var=coupling_var: self.on_channel_coupling_changed(ch, var.get()))

            self.channel_widgets[ch_name] = {
                'enable_var': enable_var,
                'color_label': color_label,
                'scale_var': scale_var,
                'coupling_var': coupling_var
            }

    def create_time_controls(self):
        time_frame = ttk.LabelFrame(self.control_frame, text="Timebase", padding=10)
        time_frame.pack(fill='x', padx=5, pady=5)

        ttk.Label(time_frame, text="Scale:").pack(anchor='w')
        self.time_scale_var = ttk.StringVar(value="1ms")
        time_scale_combo = ttk.Combobox(time_frame, textvariable=self.time_scale_var, width=15,
                                        values=["1ns", "2ns", "5ns", "10ns", "20ns", "50ns", "100ns", "200ns", "500ns",
                                                "1us", "2us", "5us", "10us", "50us", "100us", "1ms", "10ms", "100ms"],
                                        state="readonly")
        time_scale_combo.pack(fill='x', pady=2)

        ttk.Label(time_frame, text="Sample Rate:").pack(anchor='w', pady=(10, 0))
        self.sample_rate_var = ttk.StringVar()
        self.sample_rate_combo = ttk.Combobox(time_frame, textvariable=self.sample_rate_var, width=15, state="readonly")
        self.sample_rate_combo.pack(fill='x', pady=2)
        self.sample_rate_combo.bind("<<ComboboxSelected>>", self.on_sample_rate_changed)

        ttk.Label(time_frame, text="Position:").pack(anchor='w', pady=(10, 0))
        self.time_pos_var = ttk.DoubleVar()
        ttk.Scale(time_frame, from_=-50, to=50, orient='horizontal', variable=self.time_pos_var).pack(fill='x', pady=2)

    def create_trigger_controls(self):
        trigger_frame = ttk.LabelFrame(self.control_frame, text="Trigger", padding=10)
        trigger_frame.pack(fill='x', padx=5, pady=5)

        ttk.Label(trigger_frame, text="Mode:").pack(anchor='w')
        self.trigger_mode_var = ttk.StringVar(value=TriggerMode.AUTO.value)
        mode_combo = ttk.Combobox(trigger_frame, textvariable=self.trigger_mode_var,
                                  values=[mode.value for mode in TriggerMode],
                                  state="readonly", width=15)
        mode_combo.pack(fill='x', pady=2)
        mode_combo.bind("<<ComboboxSelected>>", self.on_trigger_mode_changed)

        ttk.Label(trigger_frame, text="Source:").pack(anchor='w', pady=(10, 0))
        self.trigger_source_var = ttk.StringVar(value="CH1")
        source_combo = ttk.Combobox(trigger_frame, textvariable=self.trigger_source_var,
                                    values=["CH1", "CH2", "CH3", "CH4", "EXT"],
                                    state="readonly", width=15)
        source_combo.pack(fill='x', pady=2)
        source_combo.bind("<<ComboboxSelected>>", self.on_trigger_source_changed)

        ttk.Label(trigger_frame, text="Edge:").pack(anchor='w', pady=(10, 0))
        self.trigger_edge_var = ttk.StringVar(value=TriggerEdge.RISE.value)
        edge_combo = ttk.Combobox(trigger_frame, textvariable=self.trigger_edge_var,
                                  values=[edge.value for edge in TriggerEdge],
                                  state="readonly", width=15)
        edge_combo.pack(fill='x', pady=2)
        edge_combo.bind("<<ComboboxSelected>>", self.on_trigger_edge_changed)

        ttk.Label(trigger_frame, text="Level:").pack(anchor='w', pady=(10, 0))
        level_frame = ttk.Frame(trigger_frame)
        level_frame.pack(fill='x', pady=2)
        self.trigger_level_var = ttk.DoubleVar(value=0.0)
        level_scale = ttk.Scale(level_frame, from_=-5, to=5, orient='horizontal',
                                variable=self.trigger_level_var, command=self.on_trigger_level_changed)
        level_scale.pack(side='left', fill='x', expand=True)
        self.trigger_level_label = ttk.Label(level_frame, text="0.000 V", width=8)
        self.trigger_level_label.pack(side='right')

        ttk.Button(trigger_frame, text="Force", command=self.on_force_trigger_clicked).pack(pady=(10, 0))

    def create_status_bar(self):
        meas_frame = ttk.Frame(self.status_frame)
        meas_frame.pack(fill='both', expand=True, padx=5, pady=5)
        self.measurement_labels = {}

        for i, ch_name in enumerate(['CH1', 'CH2', 'CH3', 'CH4']):
            # Lấy màu từ cấu hình kênh
            ch_color = self.controller.model.channels[ch_name].color

            ch_frame = ttk.LabelFrame(meas_frame, text=ch_name, padding=5)
            ch_frame.grid(row=0, column=i, padx=2, sticky='ew')
            self.measurement_labels[ch_name] = {}

            freq_frame = ttk.Frame(ch_frame)
            freq_frame.pack(fill='x')
            ttk.Label(freq_frame, text="F=", font=('Arial', 8)).pack(side='left')
            self.measurement_labels[ch_name]['freq'] = ttk.Label(freq_frame, text="0.000 kHz", font=('Courier', 8),
                                                                 foreground=ch_color)
            self.measurement_labels[ch_name]['freq'].pack(side='left')

            vmin_frame = ttk.Frame(ch_frame)
            vmin_frame.pack(fill='x')
            ttk.Label(vmin_frame, text="Vmin=", font=('Arial', 8)).pack(side='left')
            self.measurement_labels[ch_name]['vmin'] = ttk.Label(vmin_frame, text="0.000V", font=('Courier', 8),
                                                                 foreground=ch_color)
            self.measurement_labels[ch_name]['vmin'].pack(side='left')

            vpp_frame = ttk.Frame(ch_frame)
            vpp_frame.pack(fill='x')
            ttk.Label(vpp_frame, text="Vpp=", font=('Arial', 8)).pack(side='left')
            self.measurement_labels[ch_name]['vpp'] = ttk.Label(vpp_frame, text="0.000 V", font=('Courier', 8),
                                                                foreground=ch_color)
            self.measurement_labels[ch_name]['vpp'].pack(side='left')

        for i in range(4): meas_frame.columnconfigure(i, weight=1)

    def setup_plot(self):
        self.frame_count = 0
        self.fig = Figure(figsize=(12, 8), dpi=100, facecolor='#1e1e1e')
        self.ax = self.fig.add_subplot(111, facecolor='#1e1e1e')
        self.ax.tick_params(colors='white', labelsize=8)
        for spine in self.ax.spines.values(): spine.set_color('white')
        self.ax.grid(True, color='#404040', linestyle='-', alpha=0.3)
        self.ax.set_axisbelow(True)
        self.ax.set_xlabel('Time', color='white', fontsize=10)
        self.ax.set_ylabel('Voltage', color='white', fontsize=10)

        self.canvas = FigureCanvasTkAgg(self.fig, self.plot_frame)
        self.canvas.draw()
        self.canvas.get_tk_widget().pack(fill='both', expand=True)

        self.channel_lines = {}
        for ch_name, ch_config in self.controller.model.channels.items():
            line, = self.ax.plot([], [], color=ch_config.color, linewidth=1.5, label=ch_name, alpha=0.9)
            self.channel_lines[ch_name] = line

        scale_str = self.controller.model.timebase_config.scale
        if scale_str.endswith("ms"):
            scale_val = float(scale_str[:-2]) * 1e-3
        elif scale_str.endswith("us"):
            scale_val = float(scale_str[:-2]) * 1e-6
        elif scale_str.endswith("ns"):
            scale_val = float(scale_str[:-2]) * 1e-9
        elif scale_str.endswith("s"):
            scale_val = float(scale_str[:-1])
        else:
            scale_val = 1e-3

        total_time = scale_val * 10
        self.ax.set_xlim(-total_time / 2, total_time / 2)
        self.ax.set_ylim(-5, 5)

        self.trigger_line = self.ax.axhline(y=0, color='yellow', linestyle='--', alpha=0.7, linewidth=1)

    def start_plot_animation(self):
        self.anim = FuncAnimation(
            self.fig, self.update_plot, interval=50, blit=True, cache_frame_data=False)

    def update_plot(self, frame):
        artists = []
        try:
            level = self.trigger_level_var.get()
            self.trigger_line.set_ydata([level, level])
            artists.append(self.trigger_line)

            for ch_name, ch_config in self.controller.model.channels.items():
                if ch_config.enabled:
                    time_data, voltage_data = self.controller.model.get_channel_data(ch_name)
                    if len(time_data) > 0:
                        self.channel_lines[ch_name].set_data(time_data, voltage_data)
                        artists.append(self.channel_lines[ch_name])

            self.frame_count += 1
            if self.frame_count % 20 == 0: self.auto_scale_y_view()
            if self.frame_count % 10 == 0: self.controller.calculate_measurements()
        except Exception as e:
            print(f"Plot update error: {e}")
        return artists

    def auto_scale_y_view(self):
        try:
            all_voltage_data = np.array([])
            for ch_name, ch_config in self.controller.model.channels.items():
                if ch_config.enabled:
                    _, voltage_data = self.controller.model.get_channel_data(ch_name)
                    if len(voltage_data) > 0:
                        all_voltage_data = np.concatenate((all_voltage_data, voltage_data))

            if all_voltage_data.size > 0:
                volt_min, volt_max = np.min(all_voltage_data), np.max(all_voltage_data)
                volt_margin = max((volt_max - volt_min) * 0.1, 0.1)
                self.ax.set_ylim(volt_min - volt_margin, volt_max + volt_margin)
                self.canvas.draw_idle()
        except Exception as e:
            print(f"Auto-scale Y error: {e}")

    # Event handlers
    def on_run_clicked(self):
        if self.controller.model.device_state == DeviceState.RUNNING:
            self.controller.pause_acquisition()
        else:
            self.controller.start_acquisition()

    def on_pause_clicked(self):
        self.controller.pause_acquisition()

    def on_stop_clicked(self):
        self.controller.stop_acquisition()

    # Thêm event handler cho debug button
    def on_debug_clicked(self):
        """Xử lý khi nhấn debug button"""
        is_enabled = self.controller.toggle_debug_logging()
        if is_enabled:
            self.debug_btn.config(text="🐛 Debug", bootstyle='warning')
            self.debug_status_label.config(text="🐛 Debug: ON", foreground='orange')
            Messagebox.show_info("Debug Mode",
                                 "Debug logging enabled!\nCapture data will be saved to debug_data/ folder.")
        else:
            self.debug_btn.config(text="🐛 Debug", bootstyle='info')
            self.debug_status_label.config(text="🐛 Debug: OFF", foreground='gray')
            Messagebox.show_info("Debug Mode", "Debug logging disabled.")

    def on_channel_enabled_changed(self, channel: str, enabled: bool):
        self.controller.update_channel_enabled(channel, enabled)

    def on_channel_scale_changed(self, channel: str, scale: str):
        self.controller.update_channel_scale(channel, scale)

    def on_channel_coupling_changed(self, channel: str, coupling: str):
        self.controller.update_channel_coupling(channel, ChannelCoupling(coupling))

    def on_trigger_mode_changed(self, event=None):
        self.controller.update_trigger_mode(TriggerMode(self.trigger_mode_var.get()))

    def on_trigger_source_changed(self, event=None):
        self.controller.update_trigger_source(self.trigger_source_var.get())

    def on_trigger_edge_changed(self, event=None):
        self.controller.update_trigger_edge(TriggerEdge(self.trigger_edge_var.get()))

    def on_trigger_level_changed(self, value):
        level = float(value)
        self.trigger_level_label.config(text=f"{level:.3f} V")
        self.controller.update_trigger_level(level)

    def on_sample_rate_changed(self, event=None):
        selected_text = self.sample_rate_var.get()
        if hasattr(self, 'sample_rate_map') and selected_text in self.sample_rate_map:
            self.controller.update_sample_rate(self.sample_rate_map[selected_text])

    def on_force_trigger_clicked(self):
        self.controller.force_trigger()

    def on_auto_measure_clicked(self):
        self.controller.calculate_measurements()

    def on_save_file(self):
        from tkinter import filedialog
        filename = filedialog.asksaveasfilename(
            title="Save Waveform", defaultextension=".csv",
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")])
        if filename:
            if self.controller.save_data(filename):
                Messagebox.show_info("Save Complete", "Waveform data saved successfully!")
            else:
                Messagebox.show_error("Save Error", "Failed to save waveform data!")

    def _on_model_changed(self, event_type: str, data: Any):
        try:
            if event_type == 'device_state_changed':
                self._update_device_state_display(data)
            elif event_type == 'channel_updated':
                self._update_channel_display(data['channel'], data['config'])
            elif event_type == 'measurements_updated':
                self._update_measurement_display(data['channel'], data['measurement'])
            elif event_type == 'trigger_updated':
                self._update_trigger_display(data)
            elif event_type == 'timebase_updated':
                self._update_timebase_display(data)
        except Exception as e:
            print(f"Model change handler error: {e}")

    def _update_device_state_display(self, state: DeviceState):
        """Update device state display"""
        state_colors = {
            DeviceState.DISCONNECTED: ('● Disconnected', 'red'),
            DeviceState.CONNECTED: ('● Connected', 'green'),
            DeviceState.RUNNING: ('● Running', 'green'),
            DeviceState.PAUSED: ('● Paused', 'orange'),
            DeviceState.STOPPED: ('● Stopped', 'red')
        }

        text, color = state_colors.get(state, ('● Unknown', 'gray'))
        self.connection_label.config(text=text, foreground=color)

        # Update run button
        if state == DeviceState.RUNNING:
            self.run_btn.config(text="⏸ Pause", bootstyle='warning')
        else:
            self.run_btn.config(text="▶ Run", bootstyle='success')

    def _update_channel_display(self, channel: str, config: ChannelConfig):
        """Update channel display"""
        if channel in self.channel_widgets:
            widgets = self.channel_widgets[channel]
            widgets['enable_var'].set(config.enabled)
            widgets['scale_var'].set(config.scale)
            widgets['coupling_var'].set(config.coupling.value)
            widgets['color_label'].config(foreground=config.color)

    def _update_measurement_display(self, channel: str, measurement: MeasurementData):
        """Update measurement display"""
        if channel in self.measurement_labels:
            # Lấy màu từ cấu hình kênh
            ch_color = self.controller.model.channels[channel].color

            labels = self.measurement_labels[channel]
            labels['freq'].config(text=f"{measurement.frequency:.3f} kHz", foreground=ch_color)
            labels['vmin'].config(text=f"{measurement.voltage_min * 1000:.2f}mV", foreground=ch_color)
            labels['vpp'].config(text=f"{measurement.voltage_pp:.3f} V", foreground=ch_color)

    def _update_trigger_display(self, config: TriggerConfig):
        """Update trigger display"""
        self.trigger_mode_var.set(config.mode.value)
        self.trigger_source_var.set(config.source)
        self.trigger_edge_var.set(config.edge.value)
        self.trigger_level_var.set(config.level)

    def _update_timebase_display(self, config: TimebaseConfig):
        """Update timebase display"""
        # Update sample rate display
        if hasattr(self.controller.model.device_info, 'supported_sample_rates'):
            sample_rates = self.controller.model.device_info.supported_sample_rates
            if sample_rates:
                display_list = []
                self.sample_rate_map = {}

                for rate in sample_rates:
                    if rate >= 1e9:
                        display = f"{rate / 1e9:.2f} GHz"
                    elif rate >= 1e6:
                        display = f"{rate / 1e6:.2f} MHz"
                    elif rate >= 1e3:
                        display = f"{rate / 1e3:.2f} kHz"
                    else:
                        display = f"{rate} Hz"

                    display_list.append(display)
                    self.sample_rate_map[display] = rate

                self.sample_rate_combo['values'] = display_list

                # Set current value
                for display, rate in self.sample_rate_map.items():
                    if rate == config.sample_rate:
                        self.sample_rate_var.set(display)
                        break

        # --- Cập nhật trục X theo scale ---
        try:
            scale_str = config.scale
            # Parse scale string (ví dụ: "1ms", "10us", ...)
            if scale_str.endswith("ms"):
                scale_val = float(scale_str[:-2]) * 1e-3
            elif scale_str.endswith("us"):
                scale_val = float(scale_str[:-2]) * 1e-6
            elif scale_str.endswith("ns"):
                scale_val = float(scale_str[:-2]) * 1e-9
            elif scale_str.endswith("s"):
                scale_val = float(scale_str[:-1])
            else:
                scale_val = 1e-3  # Default 1ms

            total_time = scale_val * 10  # 10 division
            self.ax.set_xlim(-total_time / 2, total_time / 2)
            self.canvas.draw_idle()
        except Exception as e:
            print(f"Timebase display update error: {e}")


class OscilloscopeApplication:
    def __init__(self):
        self.model = None
        self.controller = None
        self.view = None
        self.root = None

    def create_application(self):
        from model import OscilloscopeModel
        from controller import OscilloscopeController, DLLHardwareInterface

        self.model = OscilloscopeModel()
        hardware = DLLHardwareInterface()
        self.controller = OscilloscopeController(self.model, hardware)

        self.root = ttk.Window(title="Professional Oscilloscope Controller", themename="darkly")
        self.root.geometry("1600x1000")
        self.root.resizable(True, True)
        self.root.minsize(1200, 800)

        self.view = OscilloscopeView(self.root, self.controller)
        return self

    def run(self):
        def on_closing():
            try:
                self.controller.cleanup()
                self.root.quit()
                self.root.destroy()
            except Exception as e:
                print(f"Error during closing: {str(e)}")
                self.root.destroy()

        self.root.protocol("WM_DELETE_WINDOW", on_closing)
        self.root.after(1000, self.controller.connect_device)
        self.root.mainloop()


def main():
    try:
        app = OscilloscopeApplication()
        app.create_application()
        app.run()
    except Exception as e:
        print(f"Application error: {str(e)}")
        Messagebox.showerror("Application Error", f"An error occurred: {str(e)}")
    finally:
        print("Application terminated.")


if __name__ == "__main__":
    main()