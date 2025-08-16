import ctypes
import time
import threading
import os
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
except ImportError:
    print("Please install matplotlib: pip install matplotlib")
    exit(1)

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
        
        # DLL setup
        self.setup_dll()
        
        # Create GUI
        self.create_widgets()
        
        # Setup plotting
        self.setup_plots()
        
        # Initialize DLL
        self.init_dll()
        
    def setup_dll(self):
        """Setup DLL loading and function definitions"""
        try:
            # Load DLL directory
            os.add_dll_directory("E:\\Debug")
            self.mdll = ctypes.WinDLL("vmmso.dll")
            
            # Define all DLL functions
            self.setup_dll_functions()
            
        except Exception as e:
            Messagebox.show_error("DLL Error", f"Failed to load DLL: {str(e)}")
            
    def setup_dll_functions(self):
        """Define all DLL function signatures"""
        # Initialization functions
        self.fInitDll = self.mdll.InitDll
        self.fInitDll.argtypes = [ctypes.c_int, ctypes.c_int]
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
        self.fSetDevNoticeCallBack = self.mdll.SetDevNoticeCallBack
        self.fIsDevAvailable = self.mdll.IsDevAvailable
        self.fIsDevAvailable.restype = ctypes.c_int
        
        # Oscilloscope functions
        self.fSetOscChannelRange = self.mdll.SetOscChannelRange
        self.fSetOscChannelRange.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int]
        self.fSetOscChannelRange.restype = ctypes.c_int
        
        self.fGetAcDc = self.mdll.GetAcDc
        self.fGetAcDc.argtypes = [ctypes.c_uint]
        self.fGetAcDc.restype = ctypes.c_int
        
        self.fGetOscSupportSampleNum = self.mdll.GetOscSupportSampleNum
        self.fGetOscSupportSampleNum.restype = ctypes.c_int
        
        self.fGetOscSupportSamples = self.mdll.GetOscSupportSamples
        self.fGetOscSupportSamples.restype = ctypes.c_int
        
        self.fSetOscSample = self.mdll.SetOscSample
        self.fSetOscSample.restype = ctypes.c_uint
        
        self.fGetOscSample = self.mdll.GetOscSample
        self.fGetOscSample.restype = ctypes.c_uint
        
        # Capture functions
        self.fGetMemoryLength = self.mdll.GetMemoryLength
        self.fGetMemoryLength.restype = ctypes.c_uint
        
        self.fCapture = self.mdll.Capture
        self.fCapture.argtypes = [ctypes.c_uint, ctypes.c_ushort, ctypes.c_byte]
        self.fCapture.restype = ctypes.c_int
        
        # Data functions
        self.fSetDataReadyCallBack = self.mdll.SetDataReadyCallBack
        self.fReadVoltageDatas = self.mdll.ReadVoltageDatas
        self.fReadVoltageDatas.restype = ctypes.c_uint
        
        # Frequency calculation functions
        self.fGetVoltageResolution = self.mdll.GetVoltageResolution
        self.fGetVoltageResolution.restype = ctypes.c_double
        
        self.fCalFreq = self.mdll.CalFreq
        self.fCalFreq.restype = ctypes.c_uint
        
        self.fGetFreq = self.mdll.GetFreq
        self.fGetFreq.restype = ctypes.c_double
        
        self.fGetPhase = self.mdll.GetPhase
        self.fGetPhase.restype = ctypes.c_double
        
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
        """Create channel configuration panel"""
        ch_frame = ttk.LabelFrame(self.left_frame, text="⚡ Channel Configuration", padding=10)
        ch_frame.pack(fill='x', padx=10, pady=(0, 10))
        
        # Channel 0
        self.create_channel_config(ch_frame, 0, "Channel 0", self.ch0_color)
        
        ttk.Separator(ch_frame, orient='horizontal').pack(fill='x', pady=10)
        
        # Channel 1
        self.create_channel_config(ch_frame, 1, "Channel 1", self.ch1_color)
        
    def create_channel_config(self, parent, channel, title, color):
        """Create individual channel configuration"""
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
        range_input_frame.pack(fill='x', pady=2)
        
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
        """Create the plotting panel"""
        plot_frame = ttk.LabelFrame(self.right_frame, text="📊 Signal Waveforms", padding=10)
        plot_frame.pack(fill='both', expand=True, padx=(10, 0))
        
        # Create matplotlib figure
        self.fig = Figure(figsize=(12, 8), dpi=100, facecolor='white')
        self.fig.suptitle('Oscilloscope Waveforms', fontsize=16, fontweight='bold')
        
        # Create subplots
        self.ax1 = self.fig.add_subplot(2, 1, 1)
        self.ax2 = self.fig.add_subplot(2, 1, 2)
        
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
        """Setup matplotlib axes"""
        # Channel 0 plot
        self.ax1.set_title('Channel 0', fontweight='bold', color=self.ch0_color)
        self.ax1.set_ylabel('Voltage (V)')
        self.ax1.grid(True, alpha=0.3)
        self.ax1.set_facecolor('#f8f9fa')
        
        # Channel 1 plot
        self.ax2.set_title('Channel 1', fontweight='bold', color=self.ch1_color)
        self.ax2.set_xlabel('Time (ms)')
        self.ax2.set_ylabel('Voltage (V)')
        self.ax2.grid(True, alpha=0.3)
        self.ax2.set_facecolor('#f8f9fa')
        
        # Initialize empty plots
        self.line1, = self.ax1.plot([], [], color=self.ch0_color, linewidth=2, alpha=0.8)
        self.line2, = self.ax2.plot([], [], color=self.ch1_color, linewidth=2, alpha=0.8)
        
        # Set initial limits
        self.ax1.set_xlim(0, 100)
        self.ax1.set_ylim(-6, 6)
        self.ax2.set_xlim(0, 100)
        self.ax2.set_ylim(-6, 6)
        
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
        
        self.plot_paused = False
        
    def setup_plots(self):
        """Setup real-time plotting"""
        # Start animation
        self.anim = FuncAnimation(self.fig, self.update_plots, interval=50, blit=False)
        
    def update_plots(self, frame):
        """Update the plots with new data"""
        if self.plot_paused or not self.capturing:
            return self.line1, self.line2
        
        try:
            if len(self.time_data) > 1:
                time_array = np.array(self.time_data)
                
                # Update Channel 0
                if self.selected_channels['ch0'].get() and len(self.ch0_data) > 1:
                    ch0_array = np.array(self.ch0_data)
                    self.line1.set_data(time_array, ch0_array)
                    
                    # Auto-scale if needed
                    if len(ch0_array) > 0:
                        y_min, y_max = np.min(ch0_array), np.max(ch0_array)
                        y_range = y_max - y_min
                        if y_range > 0:
                            self.ax1.set_ylim(y_min - y_range * 0.1, y_max + y_range * 0.1)
                
                # Update Channel 1
                if self.selected_channels['ch1'].get() and len(self.ch1_data) > 1:
                    ch1_array = np.array(self.ch1_data)
                    self.line2.set_data(time_array, ch1_array)
                    
                    # Auto-scale if needed
                    if len(ch1_array) > 0:
                        y_min, y_max = np.min(ch1_array), np.max(ch1_array)
                        y_range = y_max - y_min
                        if y_range > 0:
                            self.ax2.set_ylim(y_min - y_range * 0.1, y_max + y_range * 0.1)
                
                # Update x-axis
                if len(time_array) > 0:
                    x_min, x_max = np.min(time_array), np.max(time_array)
                    self.ax1.set_xlim(x_min, x_max)
                    self.ax2.set_xlim(x_min, x_max)
                
            self.canvas.draw_idle()
            
        except Exception as e:
            self.log_message(f"Plot update error: {str(e)}", 'error')
        
        return self.line1, self.line2
        
    def toggle_channel(self, channel):
        """Toggle channel visibility"""
        if channel == 0:
            if self.selected_channels['ch0'].get():
                self.line1.set_alpha(0.8)
                self.ax1.set_facecolor('#f8f9fa')
            else:
                self.line1.set_alpha(0.2)
                self.ax1.set_facecolor('#e9ecef')
        else:
            if self.selected_channels['ch1'].get():
                self.line2.set_alpha(0.8)
                self.ax2.set_facecolor('#f8f9fa')
            else:
                self.line2.set_alpha(0.2)
                self.ax2.set_facecolor('#e9ecef')
        
        self.canvas.draw_idle()
        
    def auto_scale_plots(self):
        """Auto-scale the plots"""
        try:
            # Auto-scale Channel 0
            if len(self.ch0_data) > 0:
                ch0_array = np.array(self.ch0_data)
                y_min, y_max = np.min(ch0_array), np.max(ch0_array)
                y_range = y_max - y_min
                if y_range > 0:
                    self.ax1.set_ylim(y_min - y_range * 0.1, y_max + y_range * 0.1)
            
            # Auto-scale Channel 1
            if len(self.ch1_data) > 0:
                ch1_array = np.array(self.ch1_data)
                y_min, y_max = np.min(ch1_array), np.max(ch1_array)
                y_range = y_max - y_min
                if y_range > 0:
                    self.ax2.set_ylim(y_min - y_range * 0.1, y_max + y_range * 0.1)
            
            # Auto-scale time axis
            if len(self.time_data) > 0:
                time_array = np.array(self.time_data)
                x_min, x_max = np.min(time_array), np.max(time_array)
                self.ax1.set_xlim(x_min, x_max)
                self.ax2.set_xlim(x_min, x_max)
            
            self.canvas.draw()
            self.log_message("Plots auto-scaled", 'info')
            
        except Exception as e:
            self.log_message(f"Auto-scale error: {str(e)}", 'error')
            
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
        
        # Clear plots
        self.line1.set_data([], [])
        self.line2.set_data([], [])
        
        # Reset axes
        self.ax1.set_xlim(0, 100)
        self.ax1.set_ylim(-6, 6)
        self.ax2.set_xlim(0, 100)
        self.ax2.set_ylim(-6, 6)
        
        self.canvas.draw()
        self.log_message("Data and plots cleared", 'info')
        
    def export_data(self):
        """Export captured data to CSV file"""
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
                
                # Write data
                for t, ch0, ch1 in zip(self.time_data, self.ch0_data, self.ch1_data):
                    f.write(f"{t:.4f},{ch0:.6f},{ch1:.6f}\n")
                    
            self.log_message(f"Data exported to {filename}", 'success')
            Messagebox.show_info("Export Complete", "Data successfully exported to CSV file")
            
        except Exception as e:
            self.log_message(f"Export error: {str(e)}", 'error')
            Messagebox.show_error("Export Error", f"Failed to export data: {str(e)}")
    
    # ====================== DLL INITIALIZATION ======================
    def init_dll(self):
        """Initialize the DLL library"""
        try:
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
            # Debug log before connection
            print("[DEBUG] Attempting device connection...")
            
            # Simulate device connection
            self.device_connected = True
            self.status_label.config(text="● Connected", bootstyle='success')
            self.device_info.config(text="Device: VirtualScope Pro")
            
            # Enable controls
            self.connect_btn.config(state='disabled')
            self.disconnect_btn.config(state='normal')
            self.reset_btn.config(state='normal')
            self.start_btn.config(state='normal')
            
            # Set default sample rates
            self.sample_combo['values'] = ['1000', '5000', '10000', '20000']
            self.sample_var.set('10000')
            
            success_msg = "Device connected successfully"
            self.log_message(success_msg, 'success')
            print(f"[DEBUG] {success_msg}")
            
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
            
            # Debug log before disconnection
            print("[DEBUG] Disconnecting device...")
            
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
            # Debug log before reset
            print("[DEBUG] Resetting device...")
            
            # Simulate device reset
            result = self.fResetDevice()
            if result == 0:
                success_msg = "Device reset successful"
                self.log_message(success_msg, 'success')
                print(f"[DEBUG] {success_msg}")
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
            if channel == 0:
                min_val = int(self.ch0_min_var.get())
                max_val = int(self.ch0_max_var.get())
                self.channel_ranges['ch0']['min'] = min_val
                self.channel_ranges['ch0']['max'] = max_val
            else:
                min_val = int(self.ch1_min_var.get())
                max_val = int(self.ch1_max_var.get())
                self.channel_ranges['ch1']['min'] = min_val
                self.channel_ranges['ch1']['max'] = max_val
                
            # Update plot scale
            self.auto_scale_plots()
            
            info_msg = f"Channel {channel} range set to [{min_val}, {max_val}] mV"
            self.log_message(info_msg, 'info')
            print(f"[DEBUG] {info_msg}")
            
        except ValueError:
            error_msg = "Invalid range value. Please enter integers."
            self.log_message(error_msg, 'error')
            print(f"[DEBUG] {error_msg}")
    
    def set_sample_rate(self):
        """Set the sample rate for capture"""
        try:
            rate = int(self.sample_var.get())
            info_msg = f"Sample rate set to {rate} Hz"
            self.log_message(info_msg, 'info')
            print(f"[DEBUG] {info_msg}")
        except ValueError:
            error_msg = "Invalid sample rate. Please select a valid value."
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
            self.capturing = True
            self.start_btn.config(state='disabled')
            self.stop_btn.config(state='normal')
            self.clear_btn.config(state='disabled')
            
            # Debug log before starting capture
            print("[DEBUG] Starting data capture...")
            
            # Start data generation thread
            self.capture_thread = threading.Thread(target=self.generate_data, daemon=True)
            self.capture_thread.start()
            
            success_msg = "Capture started"
            self.log_message(success_msg, 'success')
            print(f"[DEBUG] {success_msg}")
            
        except Exception as e:
            error_msg = f"Capture start error: {str(e)}"
            self.log_message(error_msg, 'error')
            print(f"[DEBUG] {error_msg}")
    
    def stop_capture(self):
        """Stop data capture"""
        # Debug log for button press
        print("[DEBUG] Stop Capture button pressed")
        self.log_message("Stop Capture button pressed. Stopping capture...", 'info')
        
        self.capturing = False
        self.start_btn.config(state='normal')
        self.stop_btn.config(state='disabled')
        self.clear_btn.config(state='normal')
        
        # Calculate statistics
        self.calculate_statistics()
        
        info_msg = "Capture stopped"
        self.log_message(info_msg, 'info')
        print(f"[DEBUG] {info_msg}")
    
    # ====================== DATA GENERATION ======================
    def generate_data(self):
        """Generate simulated oscilloscope data"""
        sample_rate = 100  # ms per sample
        t = 0
        
        # Debug log for data generation start
        print("[DEBUG] Data generation started")
        
        while self.capturing:
            # Debug log for each data point (optional, can be commented out for performance)
            # print(f"[DEBUG] Generating data point at t={t}ms")
            
            # Generate sine waves with different frequencies
            ch0_value = 3 * np.sin(t / 50) + 0.5 * np.sin(t / 5)
            ch1_value = 2 * np.cos(t / 30) + 0.8 * np.random.normal(scale=0.2)
            
            # Add data points
            self.time_data.append(t)
            self.ch0_data.append(ch0_value)
            self.ch1_data.append(ch1_value)
            self.data_counter += 1
            
            # Calculate statistics periodically
            if self.data_counter % 50 == 0:
                self.calculate_statistics()
            
            t += sample_rate
            time.sleep(sample_rate / 1000)  # Convert to seconds
        
        # Debug log for data generation stop
        print("[DEBUG] Data generation stopped")
    
    def calculate_statistics(self):
        """Calculate signal statistics"""
        try:
            # Debug log for statistics calculation
            # print(f"[DEBUG] Calculating statistics for {self.data_counter} data points")
            
            # Channel 0 stats
            if self.ch0_data:
                ch0_arr = np.array(self.ch0_data)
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
                ch1_arr = np.array(self.ch1_data)
                self.stats['ch1']['min'] = np.min(ch1_arr)
                self.stats['ch1']['max'] = np.max(ch1_arr)
                self.stats['ch1']['rms'] = np.sqrt(np.mean(ch1_arr**2))
                
                # Update UI
                if hasattr(self, 'ch1_stat_labels'):
                    self.ch1_stat_labels[0].config(text=f"{self.stats['ch1']['min']:.4f}")
                    self.ch1_stat_labels[1].config(text=f"{self.stats['ch1']['max']:.4f}")
                    self.ch1_stat_labels[2].config(text=f"{self.stats['ch1']['rms']:.4f}")
                    
        except Exception as e:
            error_msg = f"Statistics error: {str(e)}"
            self.log_message(error_msg, 'error')
            print(f"[DEBUG] {error_msg}")
    
    # ====================== LOGGING ======================
    def log_message(self, message, level='info'):
        """Add a message to the log panel"""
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