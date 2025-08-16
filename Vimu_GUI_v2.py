import ctypes
import time
import threading
import os
import sys
from datetime import datetime
from collections import deque
import numpy as np

try:
    import ttkbootstrap as ttk
    from ttkbootstrap.constants import *
    from ttkbootstrap.dialogs import Messagebox
except ImportError:
    print("Please install ttkbootstrap: pip install ttkbootstrap")
    exit(1)

try:
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
    from matplotlib.animation import FuncAnimation
    from matplotlib.figure import Figure
    from matplotlib.widgets import SpanSelector, Cursor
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

class OscilloscopeGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Oscilloscope Controller Pro")
        self.root.geometry("1400x900")
        
        # Initialize variables
        self.dll_initialized = False
        self.device_connected = False
        self.capturing = False
        self.selected_channels = {'ch0': ttk.BooleanVar(value=True), 'ch1': ttk.BooleanVar(value=True)}
        self.channel_ranges = {'ch0': {'min': -5000, 'max': 5000}, 'ch1': {'min': -5000, 'max': 5000}}
        self.channel_offsets = {'ch0': 0.0, 'ch1': 0.0}  # New: Channel offsets
        
        # Data storage for plotting
        self.max_data_points = 1000
        self.ch0_data = deque(maxlen=self.max_data_points)
        self.ch1_data = deque(maxlen=self.max_data_points)
        self.time_data = deque(maxlen=self.max_data_points)
        self.data_counter = 0
        
        # Channel colors
        self.ch0_color = '#FF6B6B'  # Red
        self.ch1_color = '#4ECDC4'  # Teal
        
        # Statistics
        self.stats = {
            'ch0': {'min': 0, 'max': 0, 'rms': 0, 'freq': 0, 'phase': 0},
            'ch1': {'min': 0, 'max': 0, 'rms': 0, 'freq': 0, 'phase': 0}
        }
        
        # Create GUI first to ensure widgets are initialized
        self.create_widgets()
        self.setup_plots()
        
        # DLL setup
        self.setup_dll()
        self.init_dll()
        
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
            
        except Exception as e:
            self.log_message(f"DLL load error: {str(e)}", 'error')
            Messagebox.show_error("DLL Error", f"Failed to load DLL: {str(e)}")
            
    def setup_dll_functions(self):
        """Define all DLL function signatures with proper types"""
        # Only define functions that exist in the DLL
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
            
        except Exception as e:
            self.log_message(f"DLL function setup error: {str(e)}", 'error')

    def create_widgets(self):
        """Create the GUI widgets using ttkbootstrap"""
        # Create main paned window
        self.main_paned = ttk.PanedWindow(self.root, orient='horizontal')
        self.main_paned.pack(fill='both', expand=True, padx=10, pady=10)
        
        # Left panel for controls
        self.left_frame = ttk.Frame(self.main_paned, width=400)
        self.main_paned.add(self.left_frame, weight=1)
        
        # Right panel for plots
        self.right_frame = ttk.Frame(self.main_paned)
        self.main_paned.add(self.right_frame, weight=3)
        
        self.create_control_panel()
        self.create_plot_panel()
        
    def create_control_panel(self):
        """Create the control panel"""
        # Title
        title_frame = ttk.Frame(self.left_frame)
        title_frame.pack(fill='x', padx=10, pady=(10, 20))
        
        title_label = ttk.Label(title_frame, text="🔬 Oscilloscope Controller", 
                               font=('Arial', 16, 'bold'))
        title_label.pack()
        
        subtitle_label = ttk.Label(title_frame, text="Professional Signal Analysis", 
                                  font=('Arial', 10), bootstyle='secondary')
        subtitle_label.pack()
        
        # Connection Status
        self.create_connection_panel()
        
        # Channel Configuration
        self.create_channel_panel()
        
        # Sample Rate Configuration
        self.create_sample_panel()
        
        # Control Buttons
        self.create_control_buttons()
        
        # Statistics Panel
        self.create_statistics_panel()
        
        # Log Panel
        self.create_log_panel()
        
    def create_connection_panel(self):
        """Create connection status panel"""
        conn_frame = ttk.LabelFrame(self.left_frame, text="📡 Connection Status", padding=10)
        conn_frame.pack(fill='x', padx=10, pady=(0, 10))
        
        # Status indicator
        status_frame = ttk.Frame(conn_frame)
        status_frame.pack(fill='x', pady=(0, 10))
        
        self.status_label = ttk.Label(status_frame, text="● Disconnected", 
                                     bootstyle='danger', font=('Arial', 12, 'bold'))
        self.status_label.pack(side='left')
        
        # Device info
        self.device_info = ttk.Label(status_frame, text="", bootstyle='secondary')
        self.device_info.pack(side='right')
        
        # Connection buttons
        btn_frame = ttk.Frame(conn_frame)
        btn_frame.pack(fill='x')
        
        self.connect_btn = ttk.Button(btn_frame, text="🔌 Connect", 
                                     command=self.connect_device, bootstyle='success')
        self.connect_btn.pack(side='left', padx=(0, 5))
        
        self.disconnect_btn = ttk.Button(btn_frame, text="🔌 Disconnect", 
                                        command=self.disconnect_device, 
                                        bootstyle='danger', state='disabled')
        self.disconnect_btn.pack(side='left', padx=5)
        
        self.reset_btn = ttk.Button(btn_frame, text="🔄 Reset", 
                                   command=self.reset_device, 
                                   bootstyle='warning', state='disabled')
        self.reset_btn.pack(side='right')
        
    def create_channel_panel(self):
        """Create channel configuration panel with offset controls"""
        ch_frame = ttk.LabelFrame(self.left_frame, text="⚡ Channel Configuration", padding=10)
        ch_frame.pack(fill='x', padx=10, pady=(0, 10))
        
        # Channel 0
        self.create_channel_config(ch_frame, 0, "Channel 0", self.ch0_color)
        
        ttk.Separator(ch_frame, orient='horizontal').pack(fill='x', pady=10)
        
        # Channel 1
        self.create_channel_config(ch_frame, 1, "Channel 1", self.ch1_color)
        
    def create_channel_config(self, parent, channel, title, color):
        """Create individual channel configuration with offset control"""
        ch_var = self.selected_channels[f'ch{channel}']
        
        # Channel header
        header_frame = ttk.Frame(parent)
        header_frame.pack(fill='x', pady=(0, 5))
        
        check_btn = ttk.Checkbutton(header_frame, text=f"📊 {title}", 
                                   variable=ch_var, bootstyle='round-toggle',
                                   command=lambda: self.toggle_channel(channel))
        check_btn.pack(side='left')
        
        # Color indicator
        color_label = ttk.Label(header_frame, text="●", foreground=color, 
                               font=('Arial', 16))
        color_label.pack(side='right')
        
        # Range configuration
        range_frame = ttk.Frame(parent)
        range_frame.pack(fill='x', padx=20)
        
        ttk.Label(range_frame, text="Range (mV):").pack(anchor='w')
        
        range_input_frame = ttk.Frame(range_frame)
        range_input_frame.pack(fill='x', pady=10)
        
        if channel == 0:
            self.ch0_min_var = ttk.StringVar(value="-5000")
            self.ch0_max_var = ttk.StringVar(value="5000")
            min_var, max_var = self.ch0_min_var, self.ch0_max_var
        else:
            self.ch1_min_var = ttk.StringVar(value="-5000")
            self.ch1_max_var = ttk.StringVar(value="5000")
            min_var, max_var = self.ch1_min_var, self.ch1_max_var
        
        min_entry = ttk.Entry(range_input_frame, textvariable=min_var, width=8)
        min_entry.pack(side='left')
        
        ttk.Label(range_input_frame, text=" to ").pack(side='left')
        
        max_entry = ttk.Entry(range_input_frame, textvariable=max_var, width=8)
        max_entry.pack(side='left')
        
        set_btn = ttk.Button(range_input_frame, text="Set", 
                            command=lambda: self.set_channel_range(channel),
                            bootstyle='info-outline', width=6)
        set_btn.pack(side='right')
        
        # Offset configuration
        offset_frame = ttk.Frame(parent)
        offset_frame.pack(fill='x', padx=20, pady=(5, 0))
        
        ttk.Label(offset_frame, text="Offset (V):").pack(anchor='w')
        
        offset_input_frame = ttk.Frame(offset_frame)
        offset_input_frame.pack(fill='x', pady=2)
        
        if channel == 0:
            self.ch0_offset_var = ttk.DoubleVar(value=0.0)
            offset_var = self.ch0_offset_var
        else:
            self.ch1_offset_var = ttk.DoubleVar(value=0.0)
            offset_var = self.ch1_offset_var
        
        offset_scale = ttk.Scale(offset_input_frame, from_=-5.0, to=5.0, 
                                orient='horizontal', variable=offset_var,
                                length=100, command=lambda val, ch=channel: self.set_channel_offset(ch, float(val)))
        offset_scale.pack(side='left', padx=(0, 5))
        
        offset_entry = ttk.Entry(offset_input_frame, textvariable=offset_var, width=6)
        offset_entry.pack(side='left')
        offset_entry.bind('<Return>', lambda e, ch=channel: self.set_channel_offset(ch, self.ch0_offset_var.get() if ch == 0 else self.ch1_offset_var.get()))
        
    def create_sample_panel(self):
        """Create sample rate configuration panel"""
        sample_frame = ttk.LabelFrame(self.left_frame, text="⏱️ Sample Configuration", padding=10)
        sample_frame.pack(fill='x', padx=10, pady=(0, 10))
        
        ttk.Label(sample_frame, text="Sample Rate:").pack(anchor='w')
        
        sample_input_frame = ttk.Frame(sample_frame)
        sample_input_frame.pack(fill='x', pady=5)
        
        self.sample_var = ttk.StringVar()
        self.sample_combo = ttk.Combobox(sample_input_frame, textvariable=self.sample_var, 
                                        state="readonly", bootstyle='info')
        self.sample_combo.pack(side='left', fill='x', expand=True, padx=(0, 5))
        
        set_sample_btn = ttk.Button(sample_input_frame, text="Set", 
                                   command=self.set_sample_rate,
                                   bootstyle='info-outline')
        set_sample_btn.pack(side='right')
        
    def create_control_buttons(self):
        """Create main control buttons"""
        control_frame = ttk.LabelFrame(self.left_frame, text="🎛️ Capture Control", padding=10)
        control_frame.pack(fill='x', padx=10, pady=(0, 10))
        
        btn_frame = ttk.Frame(control_frame)
        btn_frame.pack(fill='x')
        
        self.start_btn = ttk.Button(btn_frame, text="▶️ Start Capture", 
                                   command=self.start_capture,
                                   bootstyle='success', state='disabled')
        self.start_btn.pack(fill='x', pady=(0, 5))
        
        self.stop_btn = ttk.Button(btn_frame, text="⏹️ Stop Capture", 
                                  command=self.stop_capture,
                                  bootstyle='danger', state='disabled')
        self.stop_btn.pack(fill='x', pady=(0, 5))
        
        self.clear_btn = ttk.Button(btn_frame, text="🗑️ Clear Data", 
                                   command=self.clear_data,
                                   bootstyle='warning-outline')
        self.clear_btn.pack(fill='x')
        
    def create_statistics_panel(self):
        """Create statistics display panel"""
        stats_frame = ttk.LabelFrame(self.left_frame, text="📈 Signal Statistics", padding=10)
        stats_frame.pack(fill='x', padx=10, pady=(0, 10))
        
        # Create notebook for channel stats
        self.stats_notebook = ttk.Notebook(stats_frame, bootstyle='info')
        self.stats_notebook.pack(fill='both', expand=True)
        
        # Channel 0 stats
        self.ch0_stats_frame = ttk.Frame(self.stats_notebook)
        self.stats_notebook.add(self.ch0_stats_frame, text='Ch0')
        self.create_channel_stats(self.ch0_stats_frame, 0)
        
        # Channel 1 stats
        self.ch1_stats_frame = ttk.Frame(self.stats_notebook)
        self.stats_notebook.add(self.ch1_stats_frame, text='Ch1')
        self.create_channel_stats(self.ch1_stats_frame, 1)
        
    def create_channel_stats(self, parent, channel):
        """Create statistics display for a channel"""
        stats_grid = ttk.Frame(parent)
        stats_grid.pack(fill='both', expand=True, padx=10, pady=10)
        
        # Stats labels
        stats_labels = ['Min (V):', 'Max (V):', 'RMS (V):', 'Freq (Hz):', 'Phase (°):']
        
        for i, label_text in enumerate(stats_labels):
            ttk.Label(stats_grid, text=label_text, font=('Arial', 9, 'bold')).grid(
                row=i, column=0, sticky='w', pady=2)
            
            value_label = ttk.Label(stats_grid, text="0.000", font=('Courier', 9),
                                   bootstyle='secondary')
            value_label.grid(row=i, column=1, sticky='e', padx=(10, 0), pady=2)
            
            # Store references to update later
            if channel == 0:
                if not hasattr(self, 'ch0_stat_labels'):
                    self.ch0_stat_labels = []
                self.ch0_stat_labels.append(value_label)
            else:
                if not hasattr(self, 'ch1_stat_labels'):
                    self.ch1_stat_labels = []
                self.ch1_stat_labels.append(value_label)
        
        stats_grid.columnconfigure(1, weight=1)
        
    def create_log_panel(self):
        """Create log display panel"""
        log_frame = ttk.LabelFrame(self.left_frame, text="📝 System Log", padding=10)
        log_frame.pack(fill='both', expand=True, padx=10, pady=(0, 10))
        
        # Create scrolled text widget
        log_container = ttk.Frame(log_frame)
        log_container.pack(fill='both', expand=True)
        
        self.log_text = ttk.Text(log_container, height=8, font=('Courier', 9))
        log_scrollbar = ttk.Scrollbar(log_container, orient='vertical', command=self.log_text.yview)
        self.log_text.configure(yscrollcommand=log_scrollbar.set)
        
        self.log_text.pack(side='left', fill='both', expand=True)
        log_scrollbar.pack(side='right', fill='y')
        
        # Configure text tags for different log levels
        self.log_text.tag_config('info', foreground='blue')
        self.log_text.tag_config('success', foreground='green')
        self.log_text.tag_config('warning', foreground='orange')
        self.log_text.tag_config('error', foreground='red')
        
    def create_plot_panel(self):
        """Create the plotting panel with combined display"""
        plot_frame = ttk.LabelFrame(self.right_frame, text="📊 Signal Waveforms", padding=10)
        plot_frame.pack(fill='both', expand=True, padx=(10, 0))
        
        # Create matplotlib figure with a single plot
        self.fig = Figure(figsize=(12, 8), dpi=100, facecolor='white')
        self.fig.suptitle('Oscilloscope Waveforms', fontsize=16, fontweight='bold')
        
        # Create a single subplot for both channels
        self.ax = self.fig.add_subplot(111)
        
        # Configure axes
        self.setup_axes()
        
        # Create canvas
        self.canvas = FigureCanvasTkAgg(self.fig, plot_frame)
        self.canvas.draw()
        self.canvas.get_tk_widget().pack(fill='both', expand=True)
        
        # Create toolbar frame
        toolbar_frame = ttk.Frame(plot_frame)
        toolbar_frame.pack(fill='x', pady=(5, 0))
        
        # Plot control buttons
        self.create_plot_controls(toolbar_frame)
        
    def setup_axes(self):
        """Setup matplotlib axes for combined display"""
        self.ax.set_xlabel('Time (ms)')
        self.ax.set_ylabel('Voltage (V)')
        self.ax.grid(True, alpha=0.3)
        self.ax.set_facecolor('#f8f9fa')
        
        # Initialize empty plots
        self.line1, = self.ax.plot([], [], color=self.ch0_color, linewidth=1.5, alpha=0.9, label='Channel 0')
        self.line2, = self.ax.plot([], [], color=self.ch1_color, linewidth=1.5, alpha=0.9, label='Channel 1')
        
        # Add legend
        self.ax.legend(loc='upper right')
        
        # Set initial limits
        self.ax.set_xlim(0, 100)
        self.ax.set_ylim(-6, 6)
        
        # Add cursor
        self.cursor = Cursor(self.ax, useblit=True, color='gray', linewidth=0.5, alpha=0.5)
        
        plt.tight_layout()
        
    def create_plot_controls(self, parent):
        """Create plot control buttons"""
        # Auto-scale button
        auto_btn = ttk.Button(parent, text="🔍 Auto Scale", 
                             command=self.auto_scale_plots,
                             bootstyle='info-outline')
        auto_btn.pack(side='left', padx=(0, 5))
        
        # Pause/Resume button
        self.pause_btn = ttk.Button(parent, text="⏸️ Pause", 
                                   command=self.toggle_pause,
                                   bootstyle='warning-outline')
        self.pause_btn.pack(side='left', padx=5)
        
        # Export button
        export_btn = ttk.Button(parent, text="💾 Export", 
                               command=self.export_data,
                               bootstyle='secondary-outline')
        export_btn.pack(side='right')
        
        # Zoom mode button
        self.zoom_btn = ttk.Button(parent, text="🔍 Zoom Mode", 
                                  command=self.toggle_zoom,
                                  bootstyle='info-outline')
        self.zoom_btn.pack(side='left', padx=5)
        
        self.plot_paused = False
        self.zoom_mode = False
        self.span_selector = None
        
    def setup_plots(self):
        """Setup real-time plotting with blitting for performance"""
        # Start animation with blitting
        self.anim = FuncAnimation(
            self.fig, 
            self.update_plots, 
            interval=50, 
            blit=True,
            cache_frame_data=False
        )
        
    def update_plots(self, frame):
        """Update the plots with new data using blitting"""
        artists = []
        
        if self.plot_paused or not self.capturing:
            return [self.line1, self.line2]
        
        try:
            if len(self.time_data) > 1:
                time_array = np.array(self.time_data)
                
                # Update Channel 0 with offset
                if self.selected_channels['ch0'].get() and len(self.ch0_data) > 1:
                    ch0_array = np.array(self.ch0_data) + self.channel_offsets['ch0']
                    self.line1.set_data(time_array, ch0_array)
                    artists.append(self.line1)
                
                # Update Channel 1 with offset
                if self.selected_channels['ch1'].get() and len(self.ch1_data) > 1:
                    ch1_array = np.array(self.ch1_data) + self.channel_offsets['ch1']
                    self.line2.set_data(time_array, ch1_array)
                    artists.append(self.line2)
                
                # Adjust view if not in zoom mode
                if not self.zoom_mode:
                    # Auto-scale only if not paused and not in zoom mode
                    self.auto_adjust_view()
                
            return artists
            
        except Exception as e:
            self.log_message(f"Plot update error: {str(e)}", 'error')
            return artists
        
    def auto_adjust_view(self):
        """Adjust view based on visible data"""
        try:
            # Get all visible data
            visible_data = []
            if self.selected_channels['ch0'].get() and len(self.ch0_data) > 0:
                visible_data.extend(np.array(self.ch0_data) + self.channel_offsets['ch0'])
            if self.selected_channels['ch1'].get() and len(self.ch1_data) > 0:
                visible_data.extend(np.array(self.ch1_data) + self.channel_offsets['ch1'])
            
            if visible_data and len(self.time_data) > 0:
                time_array = np.array(self.time_data)
                
                # Calculate min/max for y-axis
                y_min = min(visible_data)
                y_max = max(visible_data)
                y_range = y_max - y_min
                
                # Calculate min/max for x-axis
                x_min = min(time_array)
                x_max = max(time_array)
                x_range = x_max - x_min
                
                # Apply padding only if we have a valid range
                if y_range > 0:
                    padding = y_range * 0.1
                    self.ax.set_ylim(y_min - padding, y_max + padding)
                
                if x_range > 0:
                    padding = x_range * 0.05
                    self.ax.set_xlim(x_min - padding, x_max + padding)
                
                self.canvas.draw_idle()
            
        except Exception as e:
            self.log_message(f"Auto-adjust error: {str(e)}", 'error')
        
    def toggle_channel(self, channel):
        """Toggle channel visibility"""
        if channel == 0:
            if self.selected_channels['ch0'].get():
                self.line1.set_alpha(0.9)
            else:
                self.line1.set_alpha(0.0)
        else:
            if self.selected_channels['ch1'].get():
                self.line2.set_alpha(0.9)
            else:
                self.line2.set_alpha(0.0)
        
        # Update legend
        handles, labels = self.ax.get_legend_handles_labels()
        self.ax.legend(handles, labels)
        
        self.canvas.draw_idle()
        
    def auto_scale_plots(self):
        """Auto-scale the plots to fit all data"""
        try:
            # Reset zoom mode
            self.zoom_mode = False
            self.zoom_btn.configure(bootstyle='info-outline')
            
            # Reset view to auto-scale
            self.ax.set_autoscale_on(True)
            self.ax.relim()
            self.ax.autoscale_view()
            
            self.canvas.draw()
            self.log_message("Plots auto-scaled", 'info')
            
        except Exception as e:
            self.log_message(f"Auto-scale error: {str(e)}", 'error')
            
    def toggle_zoom(self):
        """Toggle zoom mode"""
        self.zoom_mode = not self.zoom_mode
        
        if self.zoom_mode:
            self.zoom_btn.configure(bootstyle='success-outline')
            self.log_message("Zoom mode: Drag to select area", 'info')
            
            # Create span selector for zooming
            if self.span_selector:
                self.span_selector.set_active(False)
                
            self.span_selector = SpanSelector(
                self.ax,
                self.on_zoom_select,
                'horizontal',
                useblit=True,
                props=dict(alpha=0.2, facecolor='blue'),
                interactive=True,
                drag_from_anywhere=True
            )
        else:
            self.zoom_btn.configure(bootstyle='info-outline')
            if self.span_selector:
                self.span_selector.set_active(False)
            self.auto_scale_plots()
            
    def on_zoom_select(self, xmin, xmax):
        """Handle zoom area selection"""
        if self.zoom_mode:
            # Set new x limits
            self.ax.set_xlim(xmin, xmax)
            
            # Auto-scale y-axis to visible data
            y_min, y_max = float('inf'), float('-inf')
            
            # Get line data within visible x range
            if self.selected_channels['ch0'].get() and len(self.ch0_data) > 0:
                x_data = self.line1.get_xdata()
                y_data = self.line1.get_ydata()
                visible = (x_data >= xmin) & (x_data <= xmax)
                if np.any(visible):
                    y_min = min(y_min, np.min(y_data[visible]))
                    y_max = max(y_max, np.max(y_data[visible]))
            
            if self.selected_channels['ch1'].get() and len(self.ch1_data) > 0:
                x_data = self.line2.get_xdata()
                y_data = self.line2.get_ydata()
                visible = (x_data >= xmin) & (x_data <= xmax)
                if np.any(visible):
                    y_min = min(y_min, np.min(y_data[visible]))
                    y_max = max(y_max, np.max(y_data[visible]))
            
            # Apply new y limits with padding
            if y_min < y_max:
                padding = (y_max - y_min) * 0.1
                self.ax.set_ylim(y_min - padding, y_max + padding)
            
            self.canvas.draw()
            
    def toggle_pause(self):
        """Toggle plot pause/resume"""
        self.plot_paused = not self.plot_paused
        if self.plot_paused:
            self.pause_btn.configure(text="▶️ Resume")
            self.log_message("Plot display paused", 'info')
        else:
            self.pause_btn.configure(text="⏸️ Pause")
            self.log_message("Plot display resumed", 'info')
            
    def clear_data(self):
        """Clear all data and plots"""
        self.ch0_data.clear()
        self.ch1_data.clear()
        self.time_data.clear()
        self.data_counter = 0
        
        # Reset offsets
        self.channel_offsets = {'ch0': 0.0, 'ch1': 0.0}
        if hasattr(self, 'ch0_offset_var'):
            self.ch0_offset_var.set(0.0)
        if hasattr(self, 'ch1_offset_var'):
            self.ch1_offset_var.set(0.0)
        
        # Clear plots
        self.line1.set_data([], [])
        self.line2.set_data([], [])
        
        # Reset view
        self.auto_scale_plots()
        
        self.log_message("Data and plots cleared", 'info')
        
    def export_data(self):
        """Export captured data to CSV file with offset applied"""
        try:
            from tkinter import filedialog
            
            if len(self.time_data) == 0:
                Messagebox.show_warning("Warning", "No data to export")
                return
            
            filename = filedialog.asksaveasfilename(
                defaultextension=".csv",
                filetypes=[("CSV files", "*.csv"), ("All files", "*.*")],
                title="Export Data"
            )
            
            if not filename:
                return
                
            with open(filename, 'w') as f:
                # Write header
                f.write("Time (ms),Channel 0 (V),Channel 1 (V)\n")
                
                # Write data with offset applied
                for i in range(len(self.time_data)):
                    t = self.time_data[i]
                    ch0 = self.ch0_data[i] + self.channel_offsets['ch0'] if i < len(self.ch0_data) else ''
                    ch1 = self.ch1_data[i] + self.channel_offsets['ch1'] if i < len(self.ch1_data) else ''
                    f.write(f"{t:.4f},{ch0:.6f},{ch1:.6f}\n")
                    
            self.log_message(f"Data exported to {filename}", 'success')
            Messagebox.show_info("Export Complete", "Data successfully exported to CSV file")
            
        except Exception as e:
            self.log_message(f"Export error: {str(e)}", 'error')
            Messagebox.show_error("Export Error", f"Failed to export data: {str(e)}")
    
    # ====================== OFFSET CONTROL ======================
    def set_channel_offset(self, channel, offset):
        """Set vertical offset for a channel"""
        try:
            self.channel_offsets[f'ch{channel}'] = offset
            self.log_message(f"Channel {channel} offset set to {offset:.2f} V", 'info')
            
            # Update plot immediately
            if not self.plot_paused:
                self.update_plots(0)
            
        except Exception as e:
            self.log_message(f"Error setting offset: {str(e)}", 'error')
    
    # ====================== DLL INITIALIZATION ======================
    def init_dll(self):
        """Initialize the DLL library"""
        try:
            if not hasattr(self, 'fInitDll') or self.fInitDll is None:
                self.log_message("InitDll function not available", 'error')
                return
                
            # Enable log and watchdog as needed (0 for disable)
            result = self.fInitDll(0, 0)
            if result == 1:
                self.dll_initialized = True
                self.log_message("DLL initialized successfully", 'success')
                print("[DEBUG] DLL initialized successfully")
            else:
                error_msg = f"DLL initialization failed with code {result}"
                self.log_message(error_msg, 'error')
                print(f"[DEBUG] {error_msg}")
        except Exception as e:
            error_msg = f"DLL initialization error: {str(e)}"
            self.log_message(error_msg, 'error')
            print(f"[DEBUG] {error_msg}")
    
    # ====================== DEVICE MANAGEMENT ======================
    def connect_device(self):
        """Connect to the oscilloscope device"""
        # Debug log for button press
        print("[DEBUG] Connect button pressed")
        self.log_message("Connect button pressed. Attempting connection...", 'info')
        
        if not self.dll_initialized:
            error_msg = "DLL not initialized. Cannot connect."
            self.log_message(error_msg, 'error')
            print(f"[DEBUG] {error_msg}")
            return
            
        try:
            # Check if device is available
            if not hasattr(self, 'fIsDevAvailable') or self.fIsDevAvailable is None:
                self.log_message("Device availability check not available", 'error')
                return
                
            if self.fIsDevAvailable() != 1:
                self.log_message("Device not available", 'error')
                print("[DEBUG] Device not available")
                return
            
            # Get device ID (if needed)
            dev_id0 = self.fGetOnlyId0() if hasattr(self, 'fGetOnlyId0') else 0
            dev_id1 = self.fGetOnlyId1() if hasattr(self, 'fGetOnlyId1') else 0
            device_info = f"Device ID: {dev_id0}, {dev_id1}"
            
            self.device_connected = True
            self.status_label.config(text="● Connected", bootstyle='success')
            self.device_info.config(text=device_info)
            
            # Enable controls
            self.connect_btn.config(state='disabled')
            self.disconnect_btn.config(state='normal')
            self.reset_btn.config(state='normal')
            self.start_btn.config(state='normal')
            
            # Set default sample rates
            # Get supported sample rates
            if hasattr(self, 'fGetOscSupportSampleNum') and self.fGetOscSupportSampleNum is not None:
                num_samples = self.fGetOscSupportSampleNum()
                if num_samples > 0 and hasattr(self, 'fGetOscSupportSamples') and self.fGetOscSupportSamples is not None:
                    # Allocate array for samples
                    samples = (ctypes.c_uint * num_samples)()
                    ret = self.fGetOscSupportSamples(samples, num_samples)
                    if ret > 0:
                        sample_list = [str(samples[i]) for i in range(ret)]
                        self.sample_combo['values'] = sample_list
                        if sample_list:
                            self.sample_var.set(sample_list[0])
            
            self.log_message("Device connected successfully", 'success')
            print(f"[DEBUG] Device connected successfully: {device_info}")
            
        except Exception as e:
            error_msg = f"Connection error: {str(e)}"
            self.log_message(error_msg, 'error')
            print(f"[DEBUG] {error_msg}")
    
    def disconnect_device(self):
        """Disconnect from the device"""
        # Debug log for button press
        print("[DEBUG] Disconnect button pressed")
        self.log_message("Disconnect button pressed. Disconnecting...", 'info')
        
        try:
            self.stop_capture()
            
            # Simulate disconnection
            self.device_connected = False
            self.status_label.config(text="● Disconnected", bootstyle='danger')
            self.device_info.config(text="")
            
            # Disable controls
            self.connect_btn.config(state='normal')
            self.disconnect_btn.config(state='disabled')
            self.reset_btn.config(state='disabled')
            self.start_btn.config(state='disabled')
            
            info_msg = "Device disconnected"
            self.log_message(info_msg, 'info')
            print(f"[DEBUG] {info_msg}")
            
        except Exception as e:
            error_msg = f"Disconnection error: {str(e)}"
            self.log_message(error_msg, 'error')
            print(f"[DEBUG] {error_msg}")
    
    def reset_device(self):
        """Reset the connected device"""
        # Debug log for button press
        print("[DEBUG] Reset button pressed")
        self.log_message("Reset button pressed. Resetting device...", 'info')
        
        try:
            if not hasattr(self, 'fResetDevice') or self.fResetDevice is None:
                self.log_message("Reset function not available", 'error')
                return
                
            result = self.fResetDevice()
            if result == 1:
                self.log_message("Device reset successful", 'success')
                print("[DEBUG] Device reset successful")
            else:
                warning_msg = f"Device reset failed with code {result}"
                self.log_message(warning_msg, 'warning')
                print(f"[DEBUG] {warning_msg}")
            
            # Update UI after reset
            self.clear_data()
            
        except Exception as e:
            error_msg = f"Reset error: {str(e)}"
            self.log_message(error_msg, 'error')
            print(f"[DEBUG] {error_msg}")
    
    # ====================== CHANNEL CONFIGURATION ======================
    def set_channel_range(self, channel):
        """Set the voltage range for a channel"""
        try:
            if not hasattr(self, 'fSetOscChannelRange') or self.fSetOscChannelRange is None:
                self.log_message("Set channel range function not available", 'error')
                return
                
            if channel == 0:
                min_val = int(self.ch0_min_var.get())
                max_val = int(self.ch0_max_var.get())
                # Call DLL function
                result = self.fSetOscChannelRange(channel, min_val, max_val)
                if result == 1:
                    self.channel_ranges['ch0']['min'] = min_val
                    self.channel_ranges['ch0']['max'] = max_val
                else:
                    self.log_message(f"Failed to set channel {channel} range", 'error')
                    return
            else:
                min_val = int(self.ch1_min_var.get())
                max_val = int(self.ch1_max_var.get())
                result = self.fSetOscChannelRange(channel, min_val, max_val)
                if result == 1:
                    self.channel_ranges['ch1']['min'] = min_val
                    self.channel_ranges['ch1']['max'] = max_val
                else:
                    self.log_message(f"Failed to set channel {channel} range", 'error')
                    return
                
            # Update plot scale
            self.auto_scale_plots()
            
            info_msg = f"Channel {channel} range set to [{min_val}, {max_val}] mV"
            self.log_message(info_msg, 'info')
            print(f"[DEBUG] {info_msg}")
            
        except ValueError:
            error_msg = "Invalid range value. Please enter integers."
            self.log_message(error_msg, 'error')
            print(f"[DEBUG] {error_msg}")
        except Exception as e:
            error_msg = f"Error setting channel range: {str(e)}"
            self.log_message(error_msg, 'error')
            print(f"[DEBUG] {error_msg}")
    
    def set_sample_rate(self):
        """Set the sample rate for capture"""
        try:
            if not hasattr(self, 'fSetOscSample') or self.fSetOscSample is None:
                self.log_message("Set sample rate function not available", 'error')
                return
                
            rate = int(self.sample_var.get())
            # Call DLL function
            new_sample = self.fSetOscSample(rate)
            if new_sample != 0:
                info_msg = f"Sample rate set to {new_sample} Hz"
            else:
                info_msg = f"Failed to set sample rate to {rate} Hz"
            self.log_message(info_msg, 'info')
            print(f"[DEBUG] {info_msg}")
        except ValueError:
            error_msg = "Invalid sample rate. Please select a valid value."
            self.log_message(error_msg, 'error')
            print(f"[DEBUG] {error_msg}")
        except Exception as e:
            error_msg = f"Error setting sample rate: {str(e)}"
            self.log_message(error_msg, 'error')
            print(f"[DEBUG] {error_msg}")
    
    # ====================== CAPTURE CONTROL ======================
    def start_capture(self):
        """Start data capture"""
        # Debug log for button press
        print("[DEBUG] Start Capture button pressed")
        self.log_message("Start Capture button pressed. Starting capture...", 'info')
        
        if not self.device_connected:
            error_msg = "Cannot start capture: Device not connected"
            self.log_message(error_msg, 'error')
            print(f"[DEBUG] {error_msg}")
            return
            
        try:
            # Get capture channel flags
            capture_channel = 0
            if self.selected_channels['ch0'].get():
                capture_channel |= CAPTURE_CH1
            if self.selected_channels['ch1'].get():
                capture_channel |= CAPTURE_CH2
            
            # Get capture length (KB) - use memory depth or a portion
            if hasattr(self, 'fGetMemoryLength') and self.fGetMemoryLength is not None:
                memory_depth = self.fGetMemoryLength()
                capture_length = min(memory_depth, 10)  # 10KB for example
            else:
                capture_length = 10  # Default
            
            # Start capture
            if not hasattr(self, 'fCapture') or self.fCapture is None:
                self.log_message("Capture function not available", 'error')
                return
                
            real_length = self.fCapture(capture_length, capture_channel, 0)
            if real_length <= 0:
                self.log_message("Capture start failed", 'error')
                return
            
            self.capturing = True
            self.start_btn.config(state='disabled')
            self.stop_btn.config(state='normal')
            self.clear_btn.config(state='disabled')
            
            # Start data read thread
            self.capture_thread = threading.Thread(target=self.capture_data, daemon=True)
            self.capture_thread.start()
            
            success_msg = "Capture started"
            self.log_message(success_msg, 'success')
            print(f"[DEBUG] {success_msg}")
            
        except Exception as e:
            error_msg = f"Capture start error: {str(e)}"
            self.log_message(error_msg, 'error')
            print(f"[DEBUG] {error_msg}")
    
    def capture_data(self):
        """Thread function to capture and read data"""
        try:
            # Wait for capture to complete
            if hasattr(self, 'fIsDataReady') and self.fIsDataReady is not None:
                while self.capturing and self.fIsDataReady() == 0:
                    time.sleep(0.01)
            else:
                # Fallback: wait 1 second if IsDataReady not available
                time.sleep(1)
            
            if not self.capturing:
                return
                
            # Read data for each channel
            # Determine the number of points captured
            # For simplicity, we assume the same number for both channels
            # In reality, you might need to get the actual length from the capture function
            num_points = self.max_data_points  # Adjust as needed
            
            if self.selected_channels['ch0'].get() and hasattr(self, 'fReadVoltageDatas') and self.fReadVoltageDatas is not None:
                buffer = (ctypes.c_double * num_points)()
                read_len = self.fReadVoltageDatas(0, buffer, num_points)
                if read_len > 0:
                    # Convert to list and update data deque
                    self.ch0_data.clear()
                    self.ch0_data.extend(buffer[:read_len])
            
            if self.selected_channels['ch1'].get() and hasattr(self, 'fReadVoltageDatas') and self.fReadVoltageDatas is not None:
                buffer = (ctypes.c_double * num_points)()
                read_len = self.fReadVoltageDatas(1, buffer, num_points)
                if read_len > 0:
                    self.ch1_data.clear()
                    self.ch1_data.extend(buffer[:read_len])
            
            # Generate time data (assuming sample rate is set)
            if hasattr(self, 'fGetOscSample') and self.fGetOscSample is not None:
                sample_rate = self.fGetOscSample()
                if sample_rate > 0:
                    time_interval = 1.0 / sample_rate * 1000  # ms per sample
                    time_points = [i * time_interval for i in range(len(self.ch0_data))]
                    self.time_data.clear()
                    self.time_data.extend(time_points)
            
            # Update statistics
            self.calculate_statistics()
            
        except Exception as e:
            self.log_message(f"Capture error: {str(e)}", 'error')
        
        finally:
            # Ensure we stop capture state
            self.capturing = False
            self.start_btn.config(state='normal')
            self.stop_btn.config(state='disabled')
            self.clear_btn.config(state='normal')
    
    def stop_capture(self):
        """Stop data capture"""
        # Debug log for button press
        print("[DEBUG] Stop Capture button pressed")
        self.log_message("Stop Capture button pressed. Stopping capture...", 'info')
        
        try:
            if self.capturing and hasattr(self, 'fAbortCapture') and self.fAbortCapture is not None:
                # Abort the capture
                result = self.fAbortCapture()
                if result == 1:
                    self.log_message("Capture aborted", 'info')
                else:
                    self.log_message("Failed to abort capture", 'warning')
            self.capturing = False
            self.start_btn.config(state='normal')
            self.stop_btn.config(state='disabled')
            self.clear_btn.config(state='normal')
            
            info_msg = "Capture stopped"
            self.log_message(info_msg, 'info')
            print(f"[DEBUG] {info_msg}")
            
        except Exception as e:
            self.log_message(f"Error stopping capture: {str(e)}", 'error')
    
    # ====================== DATA PROCESSING ======================
    def calculate_statistics(self):
        """Calculate signal statistics with offset applied"""
        try:
            # Channel 0 stats
            if self.ch0_data:
                ch0_arr = np.array(self.ch0_data) + self.channel_offsets['ch0']
                self.stats['ch0']['min'] = np.min(ch0_arr)
                self.stats['ch0']['max'] = np.max(ch0_arr)
                self.stats['ch0']['rms'] = np.sqrt(np.mean(ch0_arr**2))
                
                # Update UI
                if hasattr(self, 'ch0_stat_labels'):
                    self.ch0_stat_labels[0].config(text=f"{self.stats['ch0']['min']:.4f}")
                    self.ch0_stat_labels[1].config(text=f"{self.stats['ch0']['max']:.4f}")
                    self.ch0_stat_labels[2].config(text=f"{self.stats['ch0']['rms']:.4f}")
            
            # Channel 1 stats
            if self.ch1_data:
                ch1_arr = np.array(self.ch1_data) + self.channel_offsets['ch1']
                self.stats['ch1']['min'] = np.min(ch1_arr)
                self.stats['ch1']['max'] = np.max(ch1_arr)
                self.stats['ch1']['rms'] = np.sqrt(np.mean(ch1_arr**2))
                
                # Update UI
                if hasattr(self, 'ch1_stat_labels'):
                    self.ch1_stat_labels[0].config(text=f"{self.stats['ch1']['min']:.4f}")
                    self.ch1_stat_labels[1].config(text=f"{self.stats['ch1']['max']:.4f}")
                    self.ch1_stat_labels[2].config(text=f"{self.stats['ch1']['rms']:.4f}")
                    
        except Exception as e:
            self.log_message(f"Statistics error: {str(e)}", 'error')
    
    # ====================== LOGGING ======================
    def log_message(self, message, level='info'):
        """Add a message to the log panel"""
        if not hasattr(self, 'log_text') or self.log_text is None:
            print(f"[LOG] {message}")
            return
            
        timestamp = datetime.now().strftime("%H:%M:%S")
        formatted_message = f"[{timestamp}] {message}\n"
        
        self.log_text.insert(END, formatted_message, level)
        self.log_text.see(END)  # Auto-scroll to bottom

# ====================== MAIN APPLICATION ======================
def main():
    root = ttk.Window(title="Oscilloscope Controller Pro", themename="darkly")
    app = OscilloscopeGUI(root)
    root.protocol("WM_DELETE_WINDOW", lambda: on_closing(root, app))
    root.mainloop()

def on_closing(root, app):
    """Handle application closing"""
    try:
        print("[DEBUG] Application closing...")
        if app.capturing:
            print("[DEBUG] Stopping capture...")
            app.stop_capture()
        if app.device_connected:
            print("[DEBUG] Disconnecting device...")
            app.disconnect_device()
        print("[DEBUG] Destroying window...")
        root.destroy()
    except Exception as e:
        print(f"[DEBUG] Error during closing: {str(e)}")
        root.destroy()

if __name__ == "__main__":
    print("[DEBUG] Application starting...")
    main()
    print("[DEBUG] Application exited")