import ctypes
import time
import threading
import os
import sys
from datetime import datetime
import numpy as np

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
    from matplotlib.widgets import SpanSelector, Cursor
    import matplotlib.patches as patches
except ImportError:
    print("Please install matplotlib: pip install matplotlib")
    exit(1)

# Define SDK constants from the documentation
TRIGGER_MODE_AUTO = 0
TRIGGER_MODE_LIANXU = 1

TRIGGER_STYLE_RISE_EDGE = 0x0001
TRIGGER_STYLE_FALL_EDGE = 0x0002
TRIGGER_STYLE_EDGE = 0x0004

TRIGGER_SOURCE_CH1 = 0
TRIGGER_SOURCE_CH2 = 1
TRIGGER_SOURCE_LOGIC0 = 16

CAPTURE_CH1 = 0x0001
CAPTURE_CH2 = 0x0002
CAPTURE_LOGIC = 0x0100

class ProfessionalOscilloscopeGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Professional Oscilloscope Controller")
        self.root.geometry("1600x1000")
        self.root.configure(bg='#2b2b2b')
        
        # Initialize variables
        self.dll_initialized = False
        self.device_connected = False
        self.capturing = False
        self.running = False
        
        # Channel configuration
        self.channels = {
            'CH1': {'enabled': False, 'color': '#00FF00', 'scale': '500mV', 'offset': 0, 'coupling': 'DC'},
            'CH2': {'enabled': False, 'color': '#FFFF00', 'scale': '1V', 'offset': 0, 'coupling': 'DC'},
            'CH3': {'enabled': True, 'color': '#FF00FF', 'scale': '1V', 'offset': 0, 'coupling': 'DC'},
            'CH4': {'enabled': False, 'color': '#00FFFF', 'scale': '1V', 'offset': 0, 'coupling': 'DC'}
        }
        
        # Timebase settings
        self.timebase = {'scale': '1us', 'position': 0}
        
        # Trigger settings
        self.trigger = {
            'mode': 'Auto',
            'source': 'CH1',
            'level': 0.0,
            'edge': 'Rise Edge',
            'coupling': 'DC'
        }
        
        # Optimized data storage with circular buffers
        self.max_data_points = 2000
        self.time_data = np.zeros(self.max_data_points, dtype=np.float64)
        self.channel_data = {ch: np.zeros(self.max_data_points, dtype=np.float64) for ch in self.channels.keys()}
        self.data_index = 0
        self.data_count = 0
        
        # Thread locking for safe data access
        self.data_lock = threading.Lock()
        
        # Measurement data
        self.measurements = {
            'CH1': {'freq': 0, 'vmin': 0, 'vmax': 0, 'vpp': 0, 'vrms': 0},
            'CH2': {'freq': 0, 'vmin': 0, 'vmax': 0, 'vpp': 0, 'vrms': 0},
            'CH3': {'freq': 0, 'vmin': 0, 'vmax': 0, 'vpp': 0, 'vrms': 0},
            'CH4': {'freq': 0, 'vmin': 0, 'vmax': 0, 'vpp': 0, 'vrms': 0}
        }
        
        # Frame counters for performance optimization
        self.frame_count = 0
        self.measurement_frame_count = 0
        
        # Create GUI
        self.create_main_layout()
        self.create_toolbar()
        self.create_plot_area()
        self.create_channel_controls()
        self.create_timebase_controls()
        self.create_trigger_controls()
        self.create_status_bar()

        # Tạo style cho toolbar
        self.create_toolbar_styles()
        
        # Setup plots with blitting
        self.setup_oscilloscope_plot()
        
        # DLL setup
        self.setup_dll()
        self.init_dll()
        
        # Start simulation data generation
        self.generate_test_data()
        
    def create_toolbar_styles(self):
        """Tạo custom styles cho toolbar"""
        style = ttk.Style()
        # Style cho các nút trong toolbar
        style.configure('Toolbar.TButton', font=('Arial', 11), padding=6)
        # Style cho các LabelFrame trong toolbar
        style.configure('Toolbar.TLabelframe.Label', font=('Arial', 10, 'bold'))
        style.configure('Toolbar.TLabelframe', padding=8)

    def create_main_layout(self):
        """Create the main layout structure"""
        # Main container
        self.main_frame = ttk.Frame(self.root)
        self.main_frame.pack(fill='both', expand=True, padx=2, pady=2)
        
        # Create main sections
        self.toolbar_frame = ttk.Frame(self.main_frame, height=100)
        self.toolbar_frame.pack(fill='x', pady=(0, 2))
        self.toolbar_frame.pack_propagate(False)
        
        # Content area
        self.content_frame = ttk.Frame(self.main_frame)
        self.content_frame.pack(fill='both', expand=True)
        
        # Left panel for plot
        self.plot_frame = ttk.Frame(self.content_frame)
        self.plot_frame.pack(side='left', fill='both', expand=True, padx=(0, 2))
        
        # Right panel for controls
        self.control_frame = ttk.Frame(self.content_frame, width=300)
        self.control_frame.pack(side='right', fill='y')
        self.control_frame.pack_propagate(False)
        
        # Status bar
        self.status_frame = ttk.Frame(self.main_frame, height=100)
        self.status_frame.pack(fill='x', side='bottom', pady=(2, 0))
        self.status_frame.pack_propagate(False)
        
    def create_toolbar(self):
        """Create the main toolbar"""
        # Sử dụng style custom cho tất cả các phần tử toolbar
        # File menu section
        file_frame = ttk.LabelFrame(self.toolbar_frame, text="File", style='Toolbar.TLabelframe')
        file_frame.pack(side='left', padx=2)
        
        # Tăng kích thước nút và padding
        ttk.Button(file_frame, text="📁 Open", style='Toolbar.TButton', 
                  command=self.open_file).pack(side='left', padx=3)
        ttk.Button(file_frame, text="💾 Save", style='Toolbar.TButton', 
                  command=self.save_file).pack(side='left', padx=3)
        
        # Control section
        control_frame = ttk.LabelFrame(self.toolbar_frame, text="Control", style='Toolbar.TLabelframe')
        control_frame.pack(side='left', padx=2)
        
        self.run_btn = ttk.Button(control_frame, text="▶ Run", style='Toolbar.TButton',
                                 command=self.toggle_run, bootstyle='success')
        self.run_btn.pack(side='left', padx=3)
        
        ttk.Button(control_frame, text="⏸ Pause", style='Toolbar.TButton',
                  command=self.pause).pack(side='left', padx=3)
        ttk.Button(control_frame, text="⏹ Stop", style='Toolbar.TButton',
                  command=self.stop).pack(side='left', padx=3)
        
        # Measurement section
        measure_frame = ttk.LabelFrame(self.toolbar_frame, text="Measure", style='Toolbar.TLabelframe')
        measure_frame.pack(side='left', padx=2)
        
        ttk.Button(measure_frame, text="📏 Cursor", style='Toolbar.TButton',
                  command=self.toggle_cursor).pack(side='left', padx=3)
        ttk.Button(measure_frame, text="📊 Auto", style='Toolbar.TButton',
                  command=self.auto_measure).pack(side='left', padx=3)
        
        # Acquisition section  
        acq_frame = ttk.LabelFrame(self.toolbar_frame, text="Acquire(A)", style='Toolbar.TLabelframe')
        acq_frame.pack(side='left', padx=2)
        
        self.acq_mode = ttk.StringVar(value="Auto Sample")
        # Tăng font size cho combobox
        acq_combo = ttk.Combobox(acq_frame, textvariable=self.acq_mode, width=12,
                                values=["Auto Sample", "Peak Detect", "Average"], 
                                state="readonly", font=('Arial', 10))
        acq_combo.pack(side='left', padx=3, pady=2)
        
        # Connection status
        status_frame = ttk.Frame(self.toolbar_frame)
        status_frame.pack(side='right', padx=10)
        
        # Tăng font size cho status
        self.connection_label = ttk.Label(status_frame, text="● Disconnected", 
                                        foreground='red', font=('Arial', 11, 'bold'))
        self.connection_label.pack(pady=5)
        
    def create_plot_area(self):
        """Create the main oscilloscope plot area"""
        # Plot container with dark theme
        plot_container = ttk.Frame(self.plot_frame, style='Dark.TFrame')
        plot_container.pack(fill='both', expand=True, padx=5, pady=5)
        
        # Create matplotlib figure with dark background
        self.fig = Figure(figsize=(12, 8), dpi=100, facecolor='#1e1e1e')
        self.ax = self.fig.add_subplot(111, facecolor='#1e1e1e')
        
        # Configure plot appearance
        self.ax.set_facecolor('#1e1e1e')
        self.ax.tick_params(colors='white', labelsize=8)
        self.ax.spines['bottom'].set_color('white')
        self.ax.spines['top'].set_color('white')
        self.ax.spines['left'].set_color('white')
        self.ax.spines['right'].set_color('white')
        
        # Grid
        self.ax.grid(True, color='#404040', linestyle='-', alpha=0.3)
        self.ax.set_axisbelow(True)
        
        # Labels
        self.ax.set_xlabel('Time', color='white', fontsize=10)
        self.ax.set_ylabel('Voltage', color='white', fontsize=10)
        
        # Create canvas
        self.canvas = FigureCanvasTkAgg(self.fig, plot_container)
        self.canvas.draw()
        self.canvas.get_tk_widget().pack(fill='both', expand=True)
        
        # Initialize channel lines
        self.channel_lines = {}
        for ch_name, ch_config in self.channels.items():
            line, = self.ax.plot([], [], color=ch_config['color'], 
                               linewidth=1.5, label=ch_name, alpha=0.9)
            self.channel_lines[ch_name] = line
        
        # Set initial limits
        self.ax.set_xlim(0, 10)
        self.ax.set_ylim(-5, 5)
        
        # Add trigger indicator
        self.trigger_line = self.ax.axhline(y=0, color='yellow', linestyle='--', 
                                           alpha=0.7, linewidth=1)
        
    def create_channel_controls(self):
        """Create channel control panel (right side)"""
        # Channel Control header
        ch_header = ttk.LabelFrame(self.control_frame, text="Channel Control", padding=10)
        ch_header.pack(fill='x', padx=5, pady=5)
        
        # Create controls for each channel
        for i, (ch_name, ch_config) in enumerate(self.channels.items()):
            self.create_channel_control(ch_header, ch_name, ch_config, i)
            
        # Logic analyzer section
        logic_frame = ttk.LabelFrame(self.control_frame, text="Logic", padding=10)
        logic_frame.pack(fill='x', padx=5, pady=5)
        
        logic_enable = ttk.Checkbutton(logic_frame, text="Logic Analyzer")
        logic_enable.pack(anchor='w')
        
        # Time controls
        time_frame = ttk.LabelFrame(self.control_frame, text="Time", padding=10)
        time_frame.pack(fill='x', padx=5, pady=5)
        
        # Time scale
        ttk.Label(time_frame, text="Scale:").pack(anchor='w')
        self.time_scale_var = ttk.StringVar(value="1us")
        time_scale = ttk.Combobox(time_frame, textvariable=self.time_scale_var, width=15,
                                 values=["1ns", "2ns", "5ns", "10ns", "20ns", "50ns", 
                                        "100ns", "200ns", "500ns", "1us", "2us", "5us",
                                        "10us", "50us", "100us", "1ms", "10ms", "100ms"],
                                 state="readonly")
        time_scale.pack(fill='x', pady=2)
        
        # Position control
        ttk.Label(time_frame, text="Position:").pack(anchor='w', pady=(10, 0))
        self.time_pos_var = ttk.DoubleVar()
        time_pos_scale = ttk.Scale(time_frame, from_=-50, to=50, orient='horizontal',
                                  variable=self.time_pos_var)
        time_pos_scale.pack(fill='x', pady=2)
        
    def create_channel_control(self, parent, ch_name, ch_config, index):
        """Create individual channel control"""
        # Channel frame
        ch_frame = ttk.LabelFrame(parent, text=ch_name, padding=5)
        ch_frame.pack(fill='x', pady=2)
        
        # Top row: Enable, probe, scale
        top_row = ttk.Frame(ch_frame)
        top_row.pack(fill='x')
        
        # Enable checkbox with color indicator
        enable_frame = ttk.Frame(top_row)
        enable_frame.pack(side='left')
        
        self.channels[ch_name]['enable_var'] = ttk.BooleanVar(value=ch_config['enabled'])
        enable_cb = ttk.Checkbutton(enable_frame, variable=self.channels[ch_name]['enable_var'],
                                   command=lambda: self.toggle_channel(ch_name))
        enable_cb.pack(side='left')
        
        # Color indicator
        color_label = ttk.Label(enable_frame, text="●", foreground=ch_config['color'], 
                               font=('Arial', 12, 'bold'))
        color_label.pack(side='left', padx=(2, 5))
        
        # Probe multiplier
        probe_frame = ttk.Frame(top_row)
        probe_frame.pack(side='left', padx=5)
        ttk.Label(probe_frame, text="X1", font=('Arial', 8)).pack()
        
        # Scale
        scale_frame = ttk.Frame(top_row)
        scale_frame.pack(side='right')
        
        self.channels[ch_name]['scale_var'] = ttk.StringVar(value=ch_config['scale'])
        scale_combo = ttk.Combobox(scale_frame, textvariable=self.channels[ch_name]['scale_var'],
                                  width=8, values=["1mV", "2mV", "5mV", "10mV", "20mV", "50mV",
                                                  "100mV", "200mV", "500mV", "1V", "2V", "5V"],
                                  state="readonly", font=('Arial', 8))
        scale_combo.pack()
        
        # Bottom row: More button and coupling
        bottom_row = ttk.Frame(ch_frame)
        bottom_row.pack(fill='x', pady=(5, 0))
        
        ttk.Button(bottom_row, text="More ▼", width=8, 
                  command=lambda: self.show_channel_options(ch_name)).pack(side='left')
        
        # Coupling
        coupling_frame = ttk.Frame(bottom_row)
        coupling_frame.pack(side='right')
        
        self.channels[ch_name]['coupling_var'] = ttk.StringVar(value=ch_config['coupling'])
        coupling_combo = ttk.Combobox(coupling_frame, textvariable=self.channels[ch_name]['coupling_var'],
                                     width=6, values=["DC", "AC", "GND"], state="readonly", 
                                     font=('Arial', 8))
        coupling_combo.pack()
        
    def create_timebase_controls(self):
        """Create timebase control section"""
        time_frame = ttk.LabelFrame(self.control_frame, text="Time", padding=10)
        time_frame.pack(fill='x', padx=5, pady=5)
        
        # Sample rate control
        ttk.Label(time_frame, text="Sample Rate:").pack(anchor='w')
        self.sample_rate_var = ttk.StringVar()
        self.sample_rate_combo = ttk.Combobox(time_frame, textvariable=self.sample_rate_var, 
                                            width=15, state="readonly")
        self.sample_rate_combo.pack(fill='x', pady=2)
        
        # Position control
        ttk.Label(time_frame, text="Position:").pack(anchor='w', pady=(10, 0))
        self.time_pos_var = ttk.DoubleVar()
        time_pos_scale = ttk.Scale(time_frame, from_=-50, to=50, orient='horizontal',
                                  variable=self.time_pos_var)
        time_pos_scale.pack(fill='x', pady=2)
        
        # Bind sample rate change event
        self.sample_rate_combo.bind("<<ComboboxSelected>>", self.on_sample_rate_changed)

    def on_sample_rate_changed(self, event=None):
        """Handle sample rate selection change"""
        if not hasattr(self, 'supported_sample_rates') or not self.device_connected:
            return
            
        selected_text = self.sample_rate_var.get()
        if selected_text in self.sample_rate_map:
            sample_rate = self.sample_rate_map[selected_text]
            self.set_sample_rate(sample_rate)

    def set_sample_rate(self, sample_rate):
        """Set sample rate to the device"""
        if not self.device_connected or not hasattr(self, 'fSetOscSample'):
            return
            
        try:
            # Convert sample rate to integer (Hz)
            sample_rate_hz = int(sample_rate)
            
            # Call SDK function to set sample rate
            result = self.fSetOscSample(sample_rate_hz)
            
            if result == sample_rate_hz:
                print(f"Sample rate set to: {sample_rate_hz} Hz")
            else:
                print(f"Failed to set sample rate. Returned: {result}")
        except Exception as e:
            print(f"Error setting sample rate: {str(e)}")

    def update_supported_sample_rates(self):
        """Update sample rate combo box with supported rates from device"""
        if not self.device_connected:
            return
            
        try:
            # Get number of supported sample rates
            num_samples = self.fGetOscSupportSampleNum()
            print(f"Device supports {num_samples} sample rates")
            
            if num_samples > 0:
                # Create buffer for sample rates
                samples_array = (ctypes.c_uint * num_samples)()
                
                # Get supported sample rates
                actual_num = self.fGetOscSupportSamples(samples_array, num_samples)
                sample_rates = list(samples_array)[:actual_num]
                
                # Generate display strings and mapping
                display_list = []
                self.sample_rate_map = {}
                self.supported_sample_rates = []
                
                for rate in sample_rates:
                    # Format for display
                    if rate >= 1e9:
                        display = f"{rate/1e9:.2f} GHz"
                    elif rate >= 1e6:
                        display = f"{rate/1e6:.2f} MHz"
                    elif rate >= 1e3:
                        display = f"{rate/1e3:.2f} kHz"
                    else:
                        display = f"{rate} Hz"
                    
                    display_list.append(display)
                    self.sample_rate_map[display] = rate
                    self.supported_sample_rates.append(rate)
                
                # Update combo box
                self.sample_rate_combo['values'] = display_list
                
                # Get current sample rate and select it
                current_rate = self.fGetOscSample()
                for display, rate in self.sample_rate_map.items():
                    if rate == current_rate:
                        self.sample_rate_var.set(display)
                        break
                else:
                    if display_list:
                        self.sample_rate_var.set(display_list[0])
                
                print(f"Sample rates updated: {display_list}")
        except Exception as e:
            print(f"Error updating sample rates: {str(e)}")
        
    def create_trigger_controls(self):
        """Create trigger control panel"""
        trigger_frame = ttk.LabelFrame(self.control_frame, text="Trigger", padding=10)
        trigger_frame.pack(fill='x', padx=5, pady=5)
        
        # Trigger mode
        ttk.Label(trigger_frame, text="Mode:").pack(anchor='w')
        self.trigger_mode_var = ttk.StringVar(value=self.trigger['mode'])
        mode_combo = ttk.Combobox(trigger_frame, textvariable=self.trigger_mode_var,
                                 values=["Auto", "Normal", "Single"], state="readonly", width=15)
        mode_combo.pack(fill='x', pady=2)
        
        # Trigger source
        ttk.Label(trigger_frame, text="Source:").pack(anchor='w', pady=(10, 0))
        self.trigger_source_var = ttk.StringVar(value=self.trigger['source'])
        source_combo = ttk.Combobox(trigger_frame, textvariable=self.trigger_source_var,
                                   values=["CH1", "CH2", "CH3", "CH4", "EXT"], state="readonly", width=15)
        source_combo.pack(fill='x', pady=2)
        
        # Trigger edge
        ttk.Label(trigger_frame, text="Edge:").pack(anchor='w', pady=(10, 0))
        self.trigger_edge_var = ttk.StringVar(value=self.trigger['edge'])
        edge_combo = ttk.Combobox(trigger_frame, textvariable=self.trigger_edge_var,
                                 values=["Rise Edge", "Fall Edge", "Either Edge"], state="readonly", width=15)
        edge_combo.pack(fill='x', pady=2)
        
        # Trigger level
        ttk.Label(trigger_frame, text="Level:").pack(anchor='w', pady=(10, 0))
        level_frame = ttk.Frame(trigger_frame)
        level_frame.pack(fill='x', pady=2)
        
        self.trigger_level_var = ttk.DoubleVar(value=self.trigger['level'])
        level_scale = ttk.Scale(level_frame, from_=-5, to=5, orient='horizontal',
                               variable=self.trigger_level_var, 
                               command=self.update_trigger_level)
        level_scale.pack(side='left', fill='x', expand=True)
        
        self.trigger_level_label = ttk.Label(level_frame, text="0.000 V", width=8)
        self.trigger_level_label.pack(side='right')
        
        # Force trigger button
        ttk.Button(trigger_frame, text="Force", command=self.force_trigger).pack(pady=(10, 0))
        
    def create_status_bar(self):
        """Create status bar with measurements"""
        # Channel measurements
        meas_frame = ttk.Frame(self.status_frame)
        meas_frame.pack(fill='both', expand=True, padx=5, pady=5)
        
        # Create measurement displays for each channel
        self.measurement_labels = {}
        for i, ch_name in enumerate(['CH1', 'CH2', 'CH3', 'CH4']):
            ch_frame = ttk.LabelFrame(meas_frame, text=ch_name, padding=5)
            ch_frame.grid(row=0, column=i, padx=2, sticky='ew')
            
            # Create measurement labels
            self.measurement_labels[ch_name] = {}
            
            # Frequency
            freq_frame = ttk.Frame(ch_frame)
            freq_frame.pack(fill='x')
            ttk.Label(freq_frame, text="F=", font=('Arial', 8)).pack(side='left')
            self.measurement_labels[ch_name]['freq'] = ttk.Label(freq_frame, text="1000.000 kHz", 
                                                               font=('Courier', 8))
            self.measurement_labels[ch_name]['freq'].pack(side='left')
            
            # Min/Max voltage
            volt_frame = ttk.Frame(ch_frame)
            volt_frame.pack(fill='x')
            ttk.Label(volt_frame, text="Vmin=", font=('Arial', 8)).pack(side='left')
            self.measurement_labels[ch_name]['vmin'] = ttk.Label(volt_frame, text="-570.18mV", 
                                                               font=('Courier', 8))
            self.measurement_labels[ch_name]['vmin'].pack(side='left')
            
            # Peak-to-peak
            vpp_frame = ttk.Frame(ch_frame)
            vpp_frame.pack(fill='x')
            ttk.Label(vpp_frame, text="Vpp=", font=('Arial', 8)).pack(side='left')
            self.measurement_labels[ch_name]['vpp'] = ttk.Label(vpp_frame, text="2.233 V", 
                                                              font=('Courier', 8))
            self.measurement_labels[ch_name]['vpp'].pack(side='left')
            
        # Configure grid weights
        for i in range(4):
            meas_frame.columnconfigure(i, weight=1)
            
        # Right side: Frequency counter and timing info
        info_frame = ttk.Frame(self.status_frame)
        info_frame.pack(side='right', fill='y', padx=5, pady=5)
        
        freq_counter_frame = ttk.LabelFrame(info_frame, text="Freq Counter", padding=5)
        freq_counter_frame.pack(fill='x', pady=2)
        
        ttk.Label(freq_counter_frame, text="1.000000 KHz", font=('Courier', 10, 'bold'),
                 foreground='green').pack()
        
        time_info_frame = ttk.LabelFrame(info_frame, text="Time", padding=5)
        time_info_frame.pack(fill='x', pady=2)
        
        ttk.Label(time_info_frame, text="1MB", font=('Arial', 8)).pack()
        ttk.Label(time_info_frame, text="100 MSa/s", font=('Arial', 8)).pack()
        
    def setup_oscilloscope_plot(self):
        """Setup the oscilloscope plot with real-time animation"""
        # Cache background for blitting
        self.canvas.draw()
        self.background = self.canvas.copy_from_bbox(self.fig.bbox)
        
        # Start animation with blitting
        self.anim = FuncAnimation(
            self.fig, 
            self.update_oscilloscope_plot, 
            interval=50, 
            blit=True, 
            cache_frame_data=False
        )
        
    def update_oscilloscope_plot(self, frame):
        """Update oscilloscope plot with new data using blitting"""
        if not self.running:
            return []
        
        artists = []
        self.frame_count += 1
        
        try:
            # Restore the background
            self.canvas.restore_region(self.background)
            
            # Update trigger level line
            level = self.trigger_level_var.get()
            self.trigger_line.set_ydata([level, level])
            artists.append(self.trigger_line)
            
            # Update each enabled channel
            for ch_name, ch_config in self.channels.items():
                if ch_config['enabled'] and self.channels[ch_name]['enable_var'].get():
                    if self.data_count > 0:
                        # Get data slices without copying
                        with self.data_lock:
                            if self.data_count < self.max_data_points:
                                time_slice = self.time_data[:self.data_count]
                                data_slice = self.channel_data[ch_name][:self.data_count]
                            else:
                                # Circular buffer access
                                time_slice = np.concatenate((
                                    self.time_data[self.data_index:], 
                                    self.time_data[:self.data_index]
                                ))
                                data_slice = np.concatenate((
                                    self.channel_data[ch_name][self.data_index:], 
                                    self.channel_data[ch_name][:self.data_index]
                                ))
                        
                        # Update plot data
                        self.channel_lines[ch_name].set_data(time_slice, data_slice)
                        self.channel_lines[ch_name].set_alpha(1.0)
                        artists.append(self.channel_lines[ch_name])
                    else:
                        self.channel_lines[ch_name].set_alpha(0.0)
                else:
                    self.channel_lines[ch_name].set_alpha(0.0)
            
            # Auto-scale every 20 frames
            if self.frame_count % 20 == 0:
                self.auto_scale_view()
                # Update background after scaling
                self.canvas.draw()
                self.background = self.canvas.copy_from_bbox(self.fig.bbox)
            
            # Update measurements every 10 frames
            if self.frame_count % 10 == 0:
                self.update_measurements()
            
            # Draw artists
            for artist in artists:
                self.ax.draw_artist(artist)
            
            # Blit the updated region
            self.canvas.blit(self.ax.bbox)
            
        except Exception as e:
            print(f"Plot update error: {e}")
        
        return artists
            
    def auto_scale_view(self):
        """Auto-scale the view based on visible data"""
        try:
            if self.data_count > 0:
                # Get time data without copying
                with self.data_lock:
                    if self.data_count < self.max_data_points:
                        time_array = self.time_data[:self.data_count]
                    else:
                        time_array = np.concatenate((
                            self.time_data[self.data_index:], 
                            self.time_data[:self.data_index]
                        ))
                
                # Find y-limits from enabled channels
                y_min, y_max = float('inf'), float('-inf')
                for ch_name, ch_config in self.channels.items():
                    if (ch_config['enabled'] and 
                        self.channels[ch_name]['enable_var'].get() and 
                        self.data_count > 0):
                        
                        # Get channel data without copying
                        with self.data_lock:
                            if self.data_count < self.max_data_points:
                                data_array = self.channel_data[ch_name][:self.data_count]
                            else:
                                data_array = np.concatenate((
                                    self.channel_data[ch_name][self.data_index:], 
                                    self.channel_data[ch_name][:self.data_index]
                                ))
                        
                        y_min = min(y_min, np.min(data_array))
                        y_max = max(y_max, np.max(data_array))
                
                if y_min < y_max:
                    margin = (y_max - y_min) * 0.1
                    self.ax.set_ylim(y_min - margin, y_max + margin)
                    
                    # Update x-limits to show all time data
                    self.ax.set_xlim(time_array.min(), time_array.max())
                    
        except Exception as e:
            print(f"Auto-scale error: {e}")
            
    def generate_test_data(self):
        """Generate test waveform data using NumPy operations"""
        def data_generator():
            t = 0
            time_step = 0.001  # 1ms steps
            while True:
                if self.running:
                    # Generate time
                    current_time = t
                    
                    # Generate waveforms using vectorized operations
                    time_points = np.array([current_time])
                    
                    # CH1 - sine wave
                    ch1_val = 2.0 * np.sin(2 * np.pi * 1000 * current_time * 1e-6) + 0.1 * np.random.normal()
                    
                    # CH2 - square wave  
                    ch2_val = 1.5 * np.sign(np.sin(2 * np.pi * 1000 * current_time * 1e-6)) + 0.05 * np.random.normal()
                    
                    # CH3 - triangle wave
                    ch3_val = 1.0 * (2 * (current_time * 1000 % 1) - 1) + 0.05 * np.random.normal()
                    
                    # CH4 - sawtooth
                    ch4_val = 0.8 * (current_time * 2000 % 1) + 0.05 * np.random.normal()
                    
                    # Update data buffers with thread locking
                    with self.data_lock:
                        # Update time data
                        self.time_data[self.data_index] = current_time
                        
                        # Update channel data
                        self.channel_data['CH1'][self.data_index] = ch1_val
                        self.channel_data['CH2'][self.data_index] = ch2_val
                        self.channel_data['CH3'][self.data_index] = ch3_val
                        self.channel_data['CH4'][self.data_index] = ch4_val
                        
                        # Update circular buffer indices
                        self.data_index = (self.data_index + 1) % self.max_data_points
                        if self.data_count < self.max_data_points:
                            self.data_count += 1
                    
                    t += time_step
                
                time.sleep(0.001)  # 1kHz update rate
                
        # Start data generation thread
        self.data_thread = threading.Thread(target=data_generator, daemon=True)
        self.data_thread.start()
        
    def update_measurements(self):
        """Update measurement displays"""
        try:
            for ch_name in self.channels.keys():
                if self.data_count > 10:
                    # Get data without copying
                    with self.data_lock:
                        if self.data_count < self.max_data_points:
                            data = self.channel_data[ch_name][:self.data_count]
                        else:
                            data = np.concatenate((
                                self.channel_data[ch_name][self.data_index:], 
                                self.channel_data[ch_name][:self.data_index]
                            ))
                    
                    # Calculate measurements
                    vmin = np.min(data)
                    vmax = np.max(data)
                    vpp = vmax - vmin
                    vrms = np.sqrt(np.mean(data**2))
                    
                    # Estimate frequency (very basic)
                    freq = 1000.0  # Default 1kHz
                    
                    # Update labels
                    if ch_name in self.measurement_labels:
                        self.measurement_labels[ch_name]['freq'].config(text=f"{freq:.3f} kHz")
                        self.measurement_labels[ch_name]['vmin'].config(text=f"{vmin*1000:.2f}mV")
                        self.measurement_labels[ch_name]['vpp'].config(text=f"{vpp:.3f} V")
                        
        except Exception as e:
            print(f"Measurement update error: {e}")
            
    # Control methods
    def toggle_run(self):
        """Toggle run/stop state"""
        self.running = not self.running
        if self.running:
            self.run_btn.config(text="⏸ Pause", bootstyle='warning')
            self.connection_label.config(text="● Running", foreground='green')
        else:
            self.run_btn.config(text="▶ Run", bootstyle='success')
            self.connection_label.config(text="● Stopped", foreground='orange')
            
    def pause(self):
        """Pause acquisition"""
        self.running = False
        self.run_btn.config(text="▶ Run", bootstyle='success')
        self.connection_label.config(text="● Paused", foreground='orange')
        
    def stop(self):
        """Stop and clear data"""
        self.running = False
        self.run_btn.config(text="▶ Run", bootstyle='success')
        self.connection_label.config(text="● Stopped", foreground='red')
        
        # Clear data with thread locking
        with self.data_lock:
            self.data_index = 0
            self.data_count = 0
            self.time_data.fill(0)
            for ch_name in self.channels.keys():
                self.channel_data[ch_name].fill(0)
        
    def toggle_channel(self, ch_name):
        """Toggle channel visibility"""
        enabled = self.channels[ch_name]['enable_var'].get()
        self.channels[ch_name]['enabled'] = enabled
        
    def update_trigger_level(self, value):
        """Update trigger level display"""
        level = float(value)
        self.trigger_level_label.config(text=f"{level:.3f} V")
        self.trigger['level'] = level
        
    def force_trigger(self):
        """Force trigger event"""
        print("Force trigger activated")
        
    def toggle_cursor(self):
        """Toggle cursor measurements"""
        print("Cursor measurements toggled")
        
    def auto_measure(self):
        """Auto measurements"""
        print("Auto measurements activated")
        
    def show_channel_options(self, ch_name):
        """Show additional channel options"""
        print(f"Channel {ch_name} options")
        
    def open_file(self):
        """Open waveform file"""
        from tkinter import filedialog
        filename = filedialog.askopenfilename(
            title="Open Waveform File",
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")]
        )
        if filename:
            print(f"Opening file: {filename}")
            
    def save_file(self):
        """Save current waveform using efficient array operations"""
        from tkinter import filedialog
        filename = filedialog.asksaveasfilename(
            title="Save Waveform",
            defaultextension=".csv",
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")]
        )
        if filename:
            try:
                # Get data with thread locking
                with self.data_lock:
                    if self.data_count < self.max_data_points:
                        time_array = self.time_data[:self.data_count]
                        ch1_array = self.channel_data['CH1'][:self.data_count]
                        ch2_array = self.channel_data['CH2'][:self.data_count]
                        ch3_array = self.channel_data['CH3'][:self.data_count]
                        ch4_array = self.channel_data['CH4'][:self.data_count]
                    else:
                        time_array = np.concatenate((
                            self.time_data[self.data_index:], 
                            self.time_data[:self.data_index]
                        ))
                        ch1_array = np.concatenate((
                            self.channel_data['CH1'][self.data_index:], 
                            self.channel_data['CH1'][:self.data_index]
                        ))
                        ch2_array = np.concatenate((
                            self.channel_data['CH2'][self.data_index:], 
                            self.channel_data['CH2'][:self.data_index]
                        ))
                        ch3_array = np.concatenate((
                            self.channel_data['CH3'][self.data_index:], 
                            self.channel_data['CH3'][:self.data_index]
                        ))
                        ch4_array = np.concatenate((
                            self.channel_data['CH4'][self.data_index:], 
                            self.channel_data['CH4'][:self.data_index]
                        ))
                
                # Save using efficient NumPy operations
                data = np.column_stack((time_array, ch1_array, ch2_array, ch3_array, ch4_array))
                header = "Time,CH1,CH2,CH3,CH4"
                np.savetxt(filename, data, delimiter=",", header=header, comments='')
                
                print(f"Waveform saved to: {filename}")
                messagebox.showinfo("Save Complete", "Waveform data saved successfully!")
            except Exception as e:
                print(f"Save error: {e}")
                messagebox.showerror("Save Error", f"Failed to save file: {e}")

    # ====================== DLL MANAGEMENT ======================
    def setup_dll(self):
        """Setup DLL loading and function definitions"""
        try:
            # Load DLL directory - adjust path as needed
            dll_path = "E:\\Debug"
            if hasattr(os, 'add_dll_directory'):
                os.add_dll_directory(dll_path)
            
            # Try loading DLL
            try:
                self.mdll = ctypes.WinDLL(os.path.join(dll_path, "vmmso.dll"))
            except Exception:
                # Try CDLL for different architectures
                self.mdll = ctypes.CDLL(os.path.join(dll_path, "vmmso.dll"))
            
            # Define all DLL functions
            self.setup_dll_functions()
            print("DLL loaded successfully")
            
        except Exception as e:
            print(f"DLL load error: {str(e)}")
            # Continue without DLL for demo purposes
            self.mdll = None
            
    def setup_dll_functions(self):
        """Define all DLL function signatures with proper types"""
        if self.mdll is None:
            return
            
        try:
            # Initialization functions
            self.fInitDll = self.mdll.InitDll
            self.fInitDll.argtypes = [ctypes.c_uint, ctypes.c_uint]
            self.fInitDll.restype = ctypes.c_int
            
            self.fFinishDll = self.mdll.FinishDll  
            self.fFinishDll.restype = ctypes.c_int
            
            # Device functions
            self.fGetOnlyId0 = self.mdll.GetOnlyId0
            self.fGetOnlyId0.restype = ctypes.c_uint
            
            self.fGetOnlyId1 = self.mdll.GetOnlyId1
            self.fGetOnlyId1.restype = ctypes.c_uint
            
            self.fResetDevice = self.mdll.ResetDevice
            self.fResetDevice.restype = ctypes.c_int
            
            # USB status functions
            self.fIsDevAvailable = self.mdll.IsDevAvailable
            self.fIsDevAvailable.restype = ctypes.c_int
            
            # Oscilloscope functions
            self.fSetOscChannelRange = self.mdll.SetOscChannelRange
            self.fSetOscChannelRange.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int]
            self.fSetOscChannelRange.restype = ctypes.c_int
            
            self.fGetOscSupportSampleNum = self.mdll.GetOscSupportSampleNum
            self.fGetOscSupportSampleNum.restype = ctypes.c_int
            
            # Only define if function exists
            if hasattr(self.mdll, 'GetOscSupportSamples'):
                self.fGetOscSupportSamples = self.mdll.GetOscSupportSamples
                self.fGetOscSupportSamples.argtypes = [ctypes.POINTER(ctypes.c_uint), ctypes.c_int]
                self.fGetOscSupportSamples.restype = ctypes.c_int
            
            self.fSetOscSample = self.mdll.SetOscSample
            self.fSetOscSample.argtypes = [ctypes.c_uint]
            self.fSetOscSample.restype = ctypes.c_uint
            
            self.fGetOscSample = self.mdll.GetOscSample
            self.fGetOscSample.restype = ctypes.c_uint
            
            # Capture functions
            self.fGetMemoryLength = self.mdll.GetMemoryLength
            self.fGetMemoryLength.restype = ctypes.c_uint
            
            self.fCapture = self.mdll.Capture
            self.fCapture.argtypes = [ctypes.c_uint, ctypes.c_ushort, ctypes.c_byte]
            self.fCapture.restype = ctypes.c_int
            
            if hasattr(self.mdll, 'AbortCapture'):
                self.fAbortCapture = self.mdll.AbortCapture
                self.fAbortCapture.restype = ctypes.c_int
            
            if hasattr(self.mdll, 'IsDataReady'):
                self.fIsDataReady = self.mdll.IsDataReady
                self.fIsDataReady.restype = ctypes.c_int
            
            # Data functions
            self.fReadVoltageDatas = self.mdll.ReadVoltageDatas
            self.fReadVoltageDatas.argtypes = [
                ctypes.c_char,  # channel
                ctypes.POINTER(ctypes.c_double),  # buffer
                ctypes.c_uint  # length
            ]
            self.fReadVoltageDatas.restype = ctypes.c_uint
            
            self.fGetVoltageResolution = self.mdll.GetVoltageResolution
            self.fGetVoltageResolution.argtypes = [ctypes.c_char]
            self.fGetVoltageResolution.restype = ctypes.c_double
            
            print("DLL functions initialized successfully")
            
        except Exception as e:
            print(f"DLL function setup error: {str(e)}")

    def init_dll(self):
        """Initialize the DLL library"""
        if self.mdll is None:
            print("DLL not loaded, running in demo mode")
            return
            
        try:
            if not hasattr(self, 'fInitDll') or self.fInitDll is None:
                print("InitDll function not available")
                return
                
            # Enable log and watchdog as needed (0 for disable)
            result = self.fInitDll(0, 0)
            if result == 1:
                self.dll_initialized = True
                print("DLL initialized successfully")
            else:
                print(f"DLL initialization failed with code {result}")
        except Exception as e:
            print(f"DLL initialization error: {str(e)}")
    
    def connect_device(self):
        """Connect to the oscilloscope device"""
        if not self.dll_initialized and self.mdll is not None:
            print("DLL not initialized. Cannot connect.")
            return
            
        try:
            if self.mdll is not None:
                # Check if device is available
                if hasattr(self, 'fIsDevAvailable') and self.fIsDevAvailable is not None:
                    if self.fIsDevAvailable() != 1:
                        print("Device not available")
                        return
                
                # Get device ID (if needed)
                dev_id0 = self.fGetOnlyId0() if hasattr(self, 'fGetOnlyId0') else 0
                dev_id1 = self.fGetOnlyId1() if hasattr(self, 'fGetOnlyId1') else 0
                device_info = f"Device ID: {dev_id0}, {dev_id1}"
                print(f"Device connected successfully: {device_info}")
            else:
                print("Running in demo mode - no hardware connection")
                
            self.device_connected = True
            self.connection_label.config(text="● Connected", foreground='green')
            
        except Exception as e:
            print(f"Connection error: {str(e)}")

        if self.device_connected and self.mdll is not None:
            # Update sample rates after connection
            self.update_supported_sample_rates()
    
    def disconnect_device(self):
        """Disconnect from the device"""
        try:
            self.stop()
            self.device_connected = False
            self.connection_label.config(text="● Disconnected", foreground='red')
            print("Device disconnected")
            
        except Exception as e:
            print(f"Disconnection error: {str(e)}")
    
    def cleanup(self):
        """Cleanup resources"""
        try:
            self.running = False
            if hasattr(self, 'data_thread'):
                self.data_thread.join(timeout=1.0)
                
            if self.dll_initialized and hasattr(self, 'fFinishDll'):
                self.fFinishDll()
                print("DLL cleanup completed")
                
        except Exception as e:
            print(f"Cleanup error: {str(e)}")

# ====================== MAIN APPLICATION ======================
def main():
    """Main application entry point"""
    root = ttk.Window(title="Professional Oscilloscope Controller", themename="darkly")
    
    # Set window icon and properties
    root.resizable(True, True)
    root.minsize(1200, 800)
    
    try:
        app = ProfessionalOscilloscopeGUI(root)
        
        # Handle window closing
        def on_closing():
            try:
                print("Application closing...")
                app.cleanup()
                root.quit()
                root.destroy()
            except Exception as e:
                print(f"Error during closing: {str(e)}")
                root.destroy()
        
        root.protocol("WM_DELETE_WINDOW", on_closing)
        
        # Auto-connect on startup (demo mode)
        root.after(1000, app.connect_device)
        
        # Start the GUI
        root.mainloop()
        
    except Exception as e:
        print(f"Application error: {str(e)}")
        messagebox.showerror("Application Error", f"An error occurred: {str(e)}")
    finally:
        try:
            root.destroy()
        except:
            pass

if __name__ == "__main__":
    print("Starting Professional Oscilloscope Controller...")
    main()
    print("Application terminated.")