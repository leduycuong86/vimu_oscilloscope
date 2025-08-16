"""
Professional Oscilloscope Controller - MVC Architecture
Refactored for better maintainability and extensibility
"""

import ctypes
import time
import threading
import os
import sys
from datetime import datetime
import numpy as np
from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Callable, Any
from dataclasses import dataclass
from enum import Enum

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


# ====================== ENUMS AND CONSTANTS ======================

class TriggerMode(Enum):
    AUTO = "Auto"
    NORMAL = "Normal"
    SINGLE = "Single"


class TriggerEdge(Enum):
    RISE = "Rise Edge"
    FALL = "Fall Edge"
    EITHER = "Either Edge"


class ChannelCoupling(Enum):
    DC = "DC"
    AC = "AC"
    GND = "GND"


class AcquisitionMode(Enum):
    AUTO_SAMPLE = "Auto Sample"
    PEAK_DETECT = "Peak Detect"
    AVERAGE = "Average"


class DeviceState(Enum):
    DISCONNECTED = "Disconnected"
    CONNECTED = "Connected"
    RUNNING = "Running"
    PAUSED = "Paused"
    STOPPED = "Stopped"


# SDK Constants
TRIGGER_MODE_AUTO = 0
TRIGGER_MODE_LIANXU = 1
TRIGGER_STYLE_RISE_EDGE = 0x0001
TRIGGER_STYLE_FALL_EDGE = 0x0002
TRIGGER_STYLE_EDGE = 0x0004
TRIGGER_SOURCE_CH1 = 0
TRIGGER_SOURCE_CH2 = 1
TRIGGER_SOURCE_CH3 = 2
TRIGGER_SOURCE_CH4 = 3
TRIGGER_SOURCE_LOGIC0 = 16
CAPTURE_CH1 = 0x0001
CAPTURE_CH2 = 0x0002
CAPTURE_CH3 = 0x0004
CAPTURE_CH4 = 0x0008
CAPTURE_LOGIC = 0x0100


# ====================== DATA MODELS ======================

@dataclass
class ChannelConfig:
    """Configuration for a single channel"""
    name: str
    enabled: bool = True
    color: str = '#00FF00'
    scale: str = '1V'
    offset: float = 0.0
    coupling: ChannelCoupling = ChannelCoupling.DC
    probe_ratio: int = 1
    range_min_mv: int = -24000  # mV
    range_max_mv: int = 24000  # mV


@dataclass
class TriggerConfig:
    """Trigger configuration"""
    mode: TriggerMode = TriggerMode.AUTO
    source: str = 'CH1'
    level: float = 0.0
    edge: TriggerEdge = TriggerEdge.RISE
    coupling: ChannelCoupling = ChannelCoupling.DC
    hw_mode: int = TRIGGER_MODE_AUTO
    hw_style: int = TRIGGER_STYLE_RISE_EDGE
    hw_source: int = TRIGGER_SOURCE_CH1


@dataclass
class TimebaseConfig:
    """Timebase configuration"""
    scale: str = '1ms'
    position: float = 0.0
    sample_rate: int = 100000000  # 100 MSa/s default


@dataclass
class MeasurementData:
    """Measurement results for a channel"""
    frequency: float = 0.0
    voltage_min: float = 0.0
    voltage_max: float = 0.0
    voltage_pp: float = 0.0
    voltage_rms: float = 0.0
    voltage_avg: float = 0.0


@dataclass
class DeviceInfo:
    """Device information"""
    device_id_0: int = 0
    device_id_1: int = 0
    available: bool = False
    memory_length: int = 0
    supported_sample_rates: List[int] = None

    def __post_init__(self):
        if self.supported_sample_rates is None:
            self.supported_sample_rates = []


# ====================== MODEL LAYER ======================

class OscilloscopeModel:
    """Model layer - manages data and business logic"""

    def __init__(self):
        # Data storage
        self.max_data_points = 2000
        self.time_data = np.zeros(self.max_data_points, dtype=np.float64)
        self.channel_data = {f'CH{i + 1}': np.zeros(self.max_data_points, dtype=np.float64)
                             for i in range(4)}
        self.data_index = 0
        self.data_count = 0
        self.data_lock = threading.Lock()
        self.trigger_point = 0

        # Configuration
        self.channels = {
            'CH1': ChannelConfig('CH1', True, '#00FF00', '500mV'),
            'CH2': ChannelConfig('CH2', False, '#FFFF00', '1V'),
            'CH3': ChannelConfig('CH3', False, '#FF00FF', '1V'),
            'CH4': ChannelConfig('CH4', False, '#00FFFF', '1V')
        }

        self.trigger_config = TriggerConfig()
        self.timebase_config = TimebaseConfig()
        self.acquisition_mode = AcquisitionMode.AUTO_SAMPLE

        # Measurements
        self.measurements = {ch: MeasurementData() for ch in self.channels.keys()}

        # Device state
        self.device_state = DeviceState.DISCONNECTED
        self.device_info = DeviceInfo()

        # Observers (for notifications)
        self.observers: List[Callable] = []

    def update_device_info(self, device_info: DeviceInfo):
        """Cập nhật thông tin thiết bị và tự động tính toán cấu hình"""
        self.device_info = device_info

        # Tính toán max_data_points dựa trên bộ nhớ thiết bị
        if device_info.memory_length > 0:
            # Chuyển đổi từ KB sang points (mỗi point = 8 bytes)
            self.max_data_points = int(device_info.memory_length * 1024 // 8)
            # Giới hạn tối đa để tránh quá tải bộ nhớ
            self.max_data_points = min(self.max_data_points, 1000000)  # Max 1M points

        # Reset bộ đệm dữ liệu
        self.time_data = np.zeros(self.max_data_points, dtype=np.float64)
        self.channel_data = {
            f'CH{i + 1}': np.zeros(self.max_data_points, dtype=np.float64)
            for i in range(4)
        }
        self.data_index = 0
        self.data_count = 0

    def add_observer(self, observer: Callable):
        """Add observer for model changes"""
        self.observers.append(observer)

    def notify_observers(self, event_type: str, data: Any = None):
        """Notify all observers of changes"""
        for observer in self.observers:
            try:
                observer(event_type, data)
            except Exception as e:
                print(f"Observer notification error: {e}")

    def update_channel_config(self, channel: str, **kwargs):
        """Update channel configuration"""
        if channel in self.channels:
            for key, value in kwargs.items():
                if hasattr(self.channels[channel], key):
                    setattr(self.channels[channel], key, value)
            self.notify_observers('channel_updated', {'channel': channel, 'config': self.channels[channel]})

    def update_trigger_config(self, **kwargs):
        """Update trigger configuration"""
        for key, value in kwargs.items():
            if hasattr(self.trigger_config, key):
                setattr(self.trigger_config, key, value)
        self.notify_observers('trigger_updated', self.trigger_config)

    def update_timebase_config(self, **kwargs):
        """Update timebase configuration"""
        for key, value in kwargs.items():
            if hasattr(self.timebase_config, key):
                setattr(self.timebase_config, key, value)
        self.notify_observers('timebase_updated', self.timebase_config)

    def set_device_state(self, state: DeviceState):
        """Update device state"""
        if self.device_state != state:
            self.device_state = state
            self.notify_observers('device_state_changed', state)

    def add_data_point(self, time_array: np.ndarray, channel_data_dict: Dict[str, np.ndarray]):
        """Add new data points from hardware capture (thread-safe)"""
        with self.data_lock:
            data_length = len(time_array)
            if data_length == 0:
                return

            # Clear old data for new capture
            self.data_index = 0
            self.data_count = min(data_length, self.max_data_points)

            # Copy time data
            self.time_data[:self.data_count] = time_array[:self.data_count]

            # Copy channel data
            for channel, data in channel_data_dict.items():
                if channel in self.channel_data and len(data) >= self.data_count:
                    self.channel_data[channel][:self.data_count] = data[:self.data_count]

            self.notify_observers('data_updated', None)

    def get_channel_data(self, channel: str) -> tuple:
        """Get channel data (thread-safe)"""
        with self.data_lock:
            if self.data_count == 0:
                return np.array([]), np.array([])

            time_slice = self.time_data[:self.data_count].copy()
            data_slice = self.channel_data[channel][:self.data_count].copy()

            return time_slice, data_slice

    def get_all_data(self) -> Dict[str, tuple]:
        """Get all channel data"""
        result = {}
        for channel in self.channels.keys():
            result[channel] = self.get_channel_data(channel)
        return result

    def clear_data(self):
        """Clear all data"""
        with self.data_lock:
            self.data_index = 0
            self.data_count = 0
            self.time_data.fill(0)
            for channel_data in self.channel_data.values():
                channel_data.fill(0)
        self.notify_observers('data_cleared', None)

    def calculate_measurements(self, channel: str):
        """Calculate measurements for a channel"""
        time_data, voltage_data = self.get_channel_data(channel)

        if len(voltage_data) < 10:
            return

        # Calculate basic measurements
        measurement = MeasurementData(
            voltage_min=float(np.min(voltage_data)),
            voltage_max=float(np.max(voltage_data)),
            voltage_pp=float(np.ptp(voltage_data)),
            voltage_rms=float(np.sqrt(np.mean(voltage_data ** 2))),
            voltage_avg=float(np.mean(voltage_data))
        )

        # Calculate frequency (simple zero-crossing method)
        if len(time_data) > 10:
            dt = np.mean(np.diff(time_data))
            if dt > 0:
                zero_crossings = np.where(np.diff(np.signbit(voltage_data - np.mean(voltage_data))))[0]
                if len(zero_crossings) > 2:
                    period_samples = np.mean(np.diff(zero_crossings)) * 2  # Full period
                    measurement.frequency = 1.0 / (period_samples * dt)

        self.measurements[channel] = measurement
        self.notify_observers('measurements_updated', {'channel': channel, 'measurement': measurement})


# ====================== HARDWARE INTERFACE ======================

class HardwareInterface(ABC):
    """Abstract interface for hardware communication"""

    @abstractmethod
    def initialize(self) -> bool:
        pass

    @abstractmethod
    def connect(self) -> bool:
        pass

    @abstractmethod
    def disconnect(self) -> bool:
        pass

    @abstractmethod
    def is_available(self) -> bool:
        pass

    @abstractmethod
    def get_device_info(self) -> DeviceInfo:
        pass

    @abstractmethod
    def set_sample_rate(self, rate: int) -> bool:
        pass

    @abstractmethod
    def get_supported_sample_rates(self) -> List[int]:
        pass

    @abstractmethod
    def start_capture(self, length_kb: int, capture_channels: int) -> bool:
        pass

    @abstractmethod
    def is_data_ready(self) -> bool:
        pass

    @abstractmethod
    def read_channel_data(self, channel: str) -> np.array:
        pass

    @abstractmethod
    def cleanup(self):
        pass

    def is_data_out_range(self, channel: str) -> bool:
        return False


class DLLHardwareInterface(HardwareInterface):
    """Real hardware interface using DLL"""

    def __init__(self, dll_path: str = "E:\\Debug"):
        self.dll_path = dll_path
        self.mdll = None
        self.initialized = False
        self.current_sample_rate = 100000000

    def initialize(self) -> bool:
        """Initialize DLL"""
        try:
            # Load DLL
            if hasattr(os, 'add_dll_directory'):
                os.add_dll_directory(self.dll_path)

            try:
                # Sửa: tải DLL với đúng kiến trúc
                if sys.maxsize > 2 ** 32:
                    print("Loading 64-bit DLL")
                    self.mdll = ctypes.WinDLL(os.path.join(self.dll_path, "vmmso.dll"))
                else:
                    print("Loading 32-bit DLL")
                    self.mdll = ctypes.CDLL(os.path.join(self.dll_path, "vmmso.dll"))
            except Exception as e:
                print(f"Error loading DLL: {e}")
                return False

            self._setup_dll_functions()

            # Initialize DLL with logging enabled for debugging
            result = self.fInitDll(1, 0)  # Enable logging
            self.initialized = (result == 1)
            print(f"DLL initialized: {self.initialized}")

            return self.initialized

        except Exception as e:
            print(f"DLL initialization error: {e}")
            return False

    def _setup_dll_functions(self):
        """Setup DLL function signatures"""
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

        self.fIsDevAvailable = self.mdll.IsDevAvailable
        self.fIsDevAvailable.restype = ctypes.c_int

        # Memory functions
        self.fGetMemoryLength = self.mdll.GetMemoryLength
        self.fGetMemoryLength.restype = ctypes.c_uint

        # Sample rate functions
        self.fGetOscSupportSampleNum = self.mdll.GetOscSupportSampleNum
        self.fGetOscSupportSampleNum.restype = ctypes.c_int

        if hasattr(self.mdll, 'GetOscSupportSamples'):
            self.fGetOscSupportSamples = self.mdll.GetOscSupportSamples
            self.fGetOscSupportSamples.argtypes = [ctypes.POINTER(ctypes.c_uint), ctypes.c_int]
            self.fGetOscSupportSamples.restype = ctypes.c_int

        self.fSetOscSample = self.mdll.SetOscSample
        self.fSetOscSample.argtypes = [ctypes.c_uint]
        self.fSetOscSample.restype = ctypes.c_uint

        self.fGetOscSample = self.mdll.GetOscSample
        self.fGetOscSample.restype = ctypes.c_uint

        # Channel range functions
        self.fSetOscChannelRange = self.mdll.SetOscChannelRange
        self.fSetOscChannelRange.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int]
        self.fSetOscChannelRange.restype = ctypes.c_int

        # Trigger functions
        self.fIsSupportHardTrigger = self.mdll.IsSupportHardTrigger
        self.fIsSupportHardTrigger.restype = ctypes.c_int

        self.fGetTriggerMode = self.mdll.GetTriggerMode
        self.fGetTriggerMode.restype = ctypes.c_uint

        self.fSetTriggerMode = self.mdll.SetTriggerMode
        self.fSetTriggerMode.argtypes = [ctypes.c_uint]

        self.fGetTriggerStyle = self.mdll.GetTriggerStyle
        self.fGetTriggerStyle.restype = ctypes.c_uint

        self.fSetTriggerStyle = self.mdll.SetTriggerStyle
        self.fSetTriggerStyle.argtypes = [ctypes.c_uint]

        self.fGetTriggerSource = self.mdll.GetTriggerSource
        self.fGetTriggerSource.restype = ctypes.c_uint

        self.fSetTriggerSource = self.mdll.SetTriggerSource
        self.fSetTriggerSource.argtypes = [ctypes.c_uint]

        self.fGetTriggerLevel = self.mdll.GetTriggerLevel
        self.fGetTriggerLevel.restype = ctypes.c_int

        self.fSetTriggerLevel = self.mdll.SetTriggerLevel
        self.fSetTriggerLevel.argtypes = [ctypes.c_int]

        # AC/DC coupling
        if hasattr(self.mdll, 'IsSupportAcDc'):
            self.fIsSupportAcDc = self.mdll.IsSupportAcDc
            self.fIsSupportAcDc.argtypes = [ctypes.c_uint]
            self.fIsSupportAcDc.restype = ctypes.c_int

            self.fSetAcDc = self.mdll.SetAcDc
            self.fSetAcDc.argtypes = [ctypes.c_uint, ctypes.c_int]

            self.fGetAcDc = self.mdll.GetAcDc
            self.fGetAcDc.argtypes = [ctypes.c_uint]
            self.fGetAcDc.restype = ctypes.c_int

        # Capture functions
        self.fCapture = self.mdll.Capture
        self.fCapture.argtypes = [ctypes.c_int, ctypes.c_ushort, ctypes.c_char]
        self.fCapture.restype = ctypes.c_int

        self.fIsDataReady = self.mdll.IsDataReady
        self.fIsDataReady.restype = ctypes.c_int

        # Data read functions
        self.fReadVoltageDatas = self.mdll.ReadVoltageDatas
        self.fReadVoltageDatas.argtypes = [
            ctypes.c_char,
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_uint
        ]
        self.fReadVoltageDatas.restype = ctypes.c_uint

        self.fReadVoltageDatasTriggerPoint = self.mdll.ReadVoltageDatasTriggerPoint
        self.fReadVoltageDatasTriggerPoint.restype = ctypes.c_uint

        self.fIsVoltageDatasOutRange = self.mdll.IsVoltageDatasOutRange
        self.fIsVoltageDatasOutRange.argtypes = [ctypes.c_char]
        self.fIsVoltageDatasOutRange.restype = ctypes.c_int

        self.fGetVoltageResolution = self.mdll.GetVoltageResolution
        self.fGetVoltageResolution.argtypes = [ctypes.c_char]
        self.fGetVoltageResolution.restype = ctypes.c_double

    def get_device_info(self) -> DeviceInfo:
        """Get device information"""
        info = DeviceInfo()
        try:
            if self.initialized:
                info.device_id_0 = self.fGetOnlyId0()
                info.device_id_1 = self.fGetOnlyId1()
                info.available = self.is_available()
                info.memory_length = self.fGetMemoryLength()  # KB
                info.supported_sample_rates = self.get_supported_sample_rates()
                info.supports_hardware_trigger = bool(self.fIsSupportHardTrigger())
                print(f"Device Info: ID0={info.device_id_0}, ID1={info.device_id_1}, Memory={info.memory_length}KB")
        except Exception as e:
            print(f"Error getting device info: {e}")

        return info

    def connect(self) -> bool:
        """Connect to device"""
        if not self.initialized:
            return False

        try:
            return self.fIsDevAvailable() == 1
        except Exception as e:
            print(f"Connection error: {e}")
            return False

    def disconnect(self) -> bool:
        """Disconnect from device"""
        return True

    def is_available(self) -> bool:
        """Check if device is available"""
        try:
            return self.initialized and self.fIsDevAvailable() == 1
        except:
            return False

    def set_sample_rate(self, rate: int) -> bool:
        """Set sample rate"""
        try:
            if self.initialized:
                result = self.fSetOscSample(rate)
                if result > 0:
                    self.current_sample_rate = result
                    print(f"Sample rate set to: {result} Hz")
                    return True
                else:
                    print(f"Failed to set sample rate to {rate} Hz")
                    return False
        except Exception as e:
            print(f"Error setting sample rate: {e}")
        return False

    def get_supported_sample_rates(self) -> List[int]:
        """Get supported sample rates"""
        try:
            if not self.initialized:
                return []

            num_samples = self.fGetOscSupportSampleNum()
            if num_samples > 0 and hasattr(self, 'fGetOscSupportSamples'):
                samples_array = (ctypes.c_uint * num_samples)()
                actual_num = self.fGetOscSupportSamples(samples_array, num_samples)
                rates = list(samples_array[:actual_num])
                print(f"Supported sample rates: {rates}")
                return rates
        except Exception as e:
            print(f"Error getting sample rates: {e}")

        return []

    def set_channel_range(self, channel: int, min_mv: int, max_mv: int) -> bool:
        """Set channel input range"""
        try:
            if self.initialized:
                result = self.fSetOscChannelRange(channel, min_mv, max_mv)
                return result == 1
        except Exception as e:
            print(f"Error setting channel range: {e}")
        return False

    def cleanup(self):
        """Cleanup resources"""
        try:
            if self.initialized and hasattr(self, 'fFinishDll'):
                self.fFinishDll()
                self.initialized = False
        except Exception as e:
            print(f"Cleanup error: {e}")

    # ===== TRIỂN KHAI CÁC PHƯƠNG THỨC MỚI =====
    def start_capture(self, length_kb: int, capture_channels: int) -> bool:
        try:
            if not self.initialized:
                return False

            # Convert capture_channels to char for API
            # Sửa: chuyển sang kiểu c_ushort (2 bytes) thay vì c_char (1 byte)
            ch_capture = ctypes.c_ushort(capture_channels)
            force_length = ctypes.c_char(0)  # Don't force length beyond 1 second

            # print(f"Starting capture: length_kb={length_kb}, channels={hex(capture_channels)}")
            result = self.fCapture(length_kb, ch_capture, force_length)

            if result > 0:
                # print(f"Capture started: requested {length_kb}KB, actual {result}KB")
                return True
            else:
                print(f"Failed to start capture, result={result}")
                return False

        except Exception as e:
            print(f"Capture error: {e}")
            return False

    def is_data_ready(self) -> bool:
        """Kiểm tra dữ liệu đã sẵn sàng chưa"""
        try:
            return self.fIsDataReady() == 1
        except:
            return False

    def get_capture_size(self) -> int:
        """Get captured data size in bytes"""
        try:
            return self.fGetMemoryLength() * 1024  # Convert KB to bytes
        except:
            return 0

    def read_channel_data(self, channel: str) -> np.array:
        """Read data from specified channel"""
        channel_map = {'CH1': 0, 'CH2': 1, 'CH3': 2, 'CH4': 3}
        if channel not in channel_map:
            return np.array([])

        try:
            # Get capture size in points
            memory_kb = self.fGetMemoryLength()
            # print(f"Reading channel {channel}: memory length = {memory_kb}KB")
            buffer_size = (memory_kb * 1024) // 8  # Convert KB to points (8 bytes per double)
            buffer_size = min(buffer_size, 1000000)  # Limit to 1M points

            # Create buffer and read data - FIXED HERE
            buffer_type = ctypes.c_double * buffer_size
            buffer = buffer_type()

            read_len = self.fReadVoltageDatas(
                ctypes.c_char(channel_map[channel]),
                ctypes.cast(buffer, ctypes.POINTER(ctypes.c_double)),  # Fixed casting
                ctypes.c_uint(buffer_size)
            )

            if read_len > 0:
                return np.frombuffer(buffer, dtype=np.float64, count=read_len)
            return np.array([])

        except Exception as e:
            print(f"Read channel error: {e}")
            return np.array([])

    def get_trigger_point(self) -> int:
        """Lấy vị trí trigger point"""
        try:
            return self.fReadVoltageDatasTriggerPoint()
        except:
            return 0

    def is_data_out_range(self, channel: str) -> bool:
        """Check if data is out of range"""
        channel_map = {'CH1': 0, 'CH2': 1}
        if channel not in channel_map:
            return False

        try:
            # Sử dụng ctypes.c_char cho channel index
            return self.fIsVoltageDatasOutRange(
                ctypes.c_char(channel_map[channel])  # Fixed: removed extra parenthesis
            ) == 1
        except:
            return False

    def configure_trigger(self, mode: int, style: int, source: int, level_mv: int):
        """Configure hardware trigger"""
        try:
            if self.initialized:
                self.fSetTriggerMode(mode)
                self.fSetTriggerStyle(style)
                self.fSetTriggerSource(source)
                self.fSetTriggerLevel(level_mv)
                print(f"Trigger configured: mode={mode}, style={style}, source={source}, level={level_mv}mV")
        except Exception as e:
            print(f"Error configuring trigger: {e}")

    def set_channel_coupling(self, channel: int, ac_coupling: bool) -> bool:
        """Set channel AC/DC coupling"""
        try:
            if self.initialized and hasattr(self, 'fSetAcDc'):
                if self.fIsSupportAcDc(channel):
                    self.fSetAcDc(channel, 1 if ac_coupling else 0)
                    return True
        except Exception as e:
            print(f"Error setting channel coupling: {e}")
        return False

    def get_voltage_resolution(self, channel: str) -> float:
        """Get voltage resolution for channel"""
        channel_map = {'CH1': 0, 'CH2': 1, 'CH3': 2, 'CH4': 3}
        if channel not in channel_map:
            return 0.0

        try:
            return self.fGetVoltageResolution(ctypes.c_char(channel_map[channel]))
        except:
            return 0.0


# ====================== OBSERVER PATTERN ======================
# ====================== CONTROLLER LAYER ======================

class OscilloscopeController:
    """Controller layer - manages business logic and coordinates between model and view"""

    def __init__(self, model: OscilloscopeModel, hardware: HardwareInterface):
        self.model = model
        self.hardware = hardware
        self.view = None  # Will be set by view
        
        self.capture_length = 0
        self.capture_channels = 0


        # Data generation
        self.data_thread = None
        self.running = False

        # Initialize hardware
        self.hardware.initialize()

    def set_view(self, view):
        """Set the view reference"""
        self.view = view

    def connect_device(self) -> bool:
        """Connect to oscilloscope device"""
        try:
            # Initialize hardware if not already initialized
            if not self.hardware.initialized:
                if not self.hardware.initialize():
                    print("Hardware initialization failed")
                    return False

            # Check device availability
            if self.hardware.connect():
                device_info = self.hardware.get_device_info()
                self.model.update_device_info(device_info)
                self.model.set_device_state(DeviceState.CONNECTED)

                # Set default sample rate
                if device_info.supported_sample_rates:
                    sample_rate = device_info.supported_sample_rates[-1]  # Highest rate
                    self.update_sample_rate(sample_rate)

                return True
            else:
                self.model.set_device_state(DeviceState.DISCONNECTED)
                return False
        except Exception as e:
            print(f"Connection error: {e}")
            self.model.set_device_state(DeviceState.DISCONNECTED)
            return False

    def disconnect_device(self):
        """Disconnect from device"""
        self.stop_acquisition()
        self.hardware.disconnect()
        self.model.set_device_state(DeviceState.DISCONNECTED)

    def start_acquisition(self):
        if self.data_thread and self.data_thread.is_alive():
            print("Restarting acquisition...")
            self.running = False
            self.data_thread.join(timeout=1.0)

        # Kiểm tra thiết bị đã kết nối chưa
        if self.model.device_state != DeviceState.CONNECTED:
            print("Device not connected, attempting to connect...")
            if not self.connect_device():
                print("Failed to connect device")
                return

        # XÓA DỮ LIỆU CŨ TRƯỚC KHI BẮT ĐẦU CAPTURE MỚI
        self.model.clear_data()
        
        # 1. Hủy capture cũ nếu còn tồn tại
        if hasattr(self.hardware, 'fAbortCapture'):
            try:
                self.hardware.fAbortCapture()
                print("Previous capture aborted.")
            except Exception as e:
                print(f"AbortCapture error: {e}")

        # 2. Reset trigger mode về AUTO
        if hasattr(self.hardware, 'fSetTriggerMode'):
            try:
                self.hardware.fSetTriggerMode(TRIGGER_MODE_AUTO)
                print("Trigger mode set to AUTO.")
            except Exception as e:
                print(f"SetTriggerMode error: {e}")
        
        # ⚠️ Thêm dòng này để đảm bảo trigger mode là AUTO
        self.hardware.fSetTriggerMode(TRIGGER_MODE_AUTO)

        # Cấu hình capture dựa trên bộ nhớ thiết bị
        memory_kb = self.model.device_info.memory_length
        capture_length = min(memory_kb, 1024)  # Giới hạn tối đa 1MB
        print(f"Capture length: {capture_length} KB")

        # Thiết lập kênh capture (CH1 + CH2)
        self.capture_length = min(memory_kb, 1024)
        self.capture_channels = CAPTURE_CH1

        # Gọi hàm capture từ SDK
        if self.hardware.start_capture(self.capture_length, self.capture_channels):
            self.running = True
            self.model.set_device_state(DeviceState.RUNNING)
            self.data_thread = threading.Thread(target=self._data_read_loop, daemon=True)
            self.data_thread.start()
            print("Capture started successfully")
        else:
            print("Failed to start capture in controller")

    def _data_read_loop(self):
        """Loop to read data from hardware"""
        while self.running:
            try:
                if self.hardware.is_data_ready():
                    # Get the sample rate
                    sample_rate = self.model.timebase_config.sample_rate
                    # print(f"Data ready, sample rate: {sample_rate} Hz")

                    # Get trigger point and total points
                    trigger_idx = self.hardware.get_trigger_point()
                    total_points = self.hardware.get_capture_size() // 8  # Each point is 8 bytes

                    # Only process if we have valid data
                    if total_points > 0 and trigger_idx >= 0 and trigger_idx < total_points:
                        # Create time array relative to trigger point
                        time_data = (np.arange(total_points) - trigger_idx) / sample_rate
                        # print(f"Trigger index: {trigger_idx}, Total points: {total_points}")
                        # print(f"Time data range: {time_data[0]} to {time_data[-1]} seconds")

                        # Read data for all active channels
                        channel_data_dict = {}
                        for ch_name, config in self.model.channels.items():
                            if config.enabled and ch_name in ['CH1', 'CH2']:
                                data = self.hardware.read_channel_data(ch_name)
                                if data.size > 0:
                                    channel_data_dict[ch_name] = data

                        # Update model with new capture data
                        if channel_data_dict:
                            self.model.add_data_point(time_data, channel_data_dict)

                        self.hardware.start_capture(self.capture_length, self.capture_channels)

                    # Check for out-of-range
                    for channel in ['CH1', 'CH2']:
                        if self.model.channels[channel].enabled and self.hardware.is_data_out_range(channel):
                            print(f"Warning: {channel} data out of range!")

                time.sleep(0.01)  # Reduce CPU load
            except Exception as e:
                print(f"Data read error: {e}")
                break

    def stop_acquisition(self):
        """Stop data acquisition"""
        self.running = False
        if self.data_thread:
            self.data_thread.join(timeout=1.0)
        self.model.set_device_state(DeviceState.STOPPED)
        self.model.clear_data()

    def pause_acquisition(self):
        """Pause data acquisition"""
        self.running = False
        self.model.set_device_state(DeviceState.PAUSED)

    def update_channel_enabled(self, channel: str, enabled: bool):
        """Update channel enabled state"""
        self.model.update_channel_config(channel, enabled=enabled)

    def update_channel_scale(self, channel: str, scale: str):
        """Update channel scale"""
        self.model.update_channel_config(channel, scale=scale)

    def update_channel_coupling(self, channel: str, coupling: ChannelCoupling):
        """Update channel coupling"""
        self.model.update_channel_config(channel, coupling=coupling)

    def update_trigger_mode(self, mode: TriggerMode):
        """Update trigger mode"""
        self.model.update_trigger_config(mode=mode)

    def update_trigger_level(self, level: float):
        """Update trigger level"""
        self.model.update_trigger_config(level=level)

    def update_trigger_source(self, source: str):
        """Update trigger source"""
        self.model.update_trigger_config(source=source)

    def update_trigger_edge(self, edge: TriggerEdge):
        """Update trigger edge"""
        self.model.update_trigger_config(edge=edge)

    def update_sample_rate(self, rate: int) -> bool:        
        # Nếu đang chạy, cần restart capture
        if self.running:
            self.stop_acquisition()
            self.start_acquisition()

        if self.hardware.set_sample_rate(rate):
            # Tính toán lại timebase scale
            time_per_point = 1.0 / rate
            time_scale = time_per_point * self.model.max_data_points / 10  # Cho 10 divisions

            # Chuyển đổi sang định dạng hiển thị
            scale_str = self._format_time_scale(time_scale)

            # Cập nhật model
            self.model.update_timebase_config(
                sample_rate=rate,
                scale=scale_str
            )
            return True
        return False

    def _format_time_scale(self, seconds: float) -> str:
        """Chuyển đổi giá trị thời gian sang định dạng hiển thị"""
        if seconds >= 1:
            return f"{seconds:.1f}s"
        elif seconds >= 0.001:
            return f"{seconds * 1000:.1f}ms"
        elif seconds >= 0.000001:
            return f"{seconds * 1e6:.1f}us"
        else:
            return f"{seconds * 1e9:.1f}ns"

    def force_trigger(self):
        """Force trigger event"""
        print("Force trigger activated")
        # Implement hardware trigger if needed

    def save_data(self, filename: str) -> bool:
        """Save current data to file"""
        try:
            all_data = self.model.get_all_data()

            if not any(len(data[0]) > 0 for data in all_data.values()):
                return False

            # Get time data from first non-empty channel
            time_data = None
            for channel_data in all_data.values():
                if len(channel_data[0]) > 0:
                    time_data = channel_data[0]
                    break

            if time_data is None:
                return False

            # Prepare data matrix
            data_matrix = [time_data]
            header = ["Time"]

            for ch_name in ['CH1', 'CH2', 'CH3', 'CH4']:
                if len(all_data[ch_name][1]) > 0:
                    data_matrix.append(all_data[ch_name][1])
                else:
                    data_matrix.append(np.zeros_like(time_data))
                header.append(ch_name)

            # Save to CSV
            data_array = np.column_stack(data_matrix)
            np.savetxt(filename, data_array, delimiter=",", header=",".join(header), comments='')

            return True

        except Exception as e:
            print(f"Save error: {e}")
            return False

    def calculate_measurements(self):
        """Calculate measurements for all enabled channels"""
        for channel, config in self.model.channels.items():
            if config.enabled:
                self.model.calculate_measurements(channel)

    def cleanup(self):
        """Cleanup resources"""
        try:
            if self.initialized and hasattr(self, 'fFinishDll'):
                self.fFinishDll()
                self.initialized = False
                print("DLL cleanup completed")
        except Exception as e:
            print(f"Cleanup error: {e}")


# ====================== VIEW LAYER ======================

class OscilloscopeView:
    """View layer - handles all GUI components and user interactions"""

    def __init__(self, root, controller: OscilloscopeController):
        self.root = root
        self.controller = controller
        self.controller.set_view(self)

        # Subscribe to model changes
        self.controller.model.add_observer(self._on_model_changed)

        # Initialize GUI components
        self.setup_styles()
        self.create_layout()
        self.create_widgets()
        self.setup_plot()

        # Start plot animation
        self.start_plot_animation()

    def setup_styles(self):
        """Setup custom styles"""
        self.style = ttk.Style()
        self.style.configure('Toolbar.TButton', font=('Arial', 11), padding=6)
        self.style.configure('Toolbar.TLabelframe.Label', font=('Arial', 10, 'bold'))
        self.style.configure('Toolbar.TLabelframe', padding=8)

    def create_layout(self):
        """Create main layout structure"""
        self.main_frame = ttk.Frame(self.root)
        self.main_frame.pack(fill='both', expand=True, padx=2, pady=2)

        # Toolbar
        self.toolbar_frame = ttk.Frame(self.main_frame, height=100)
        self.toolbar_frame.pack(fill='x', pady=(0, 2))
        self.toolbar_frame.pack_propagate(False)

        # Content area
        self.content_frame = ttk.Frame(self.main_frame)
        self.content_frame.pack(fill='both', expand=True)

        # Plot area
        self.plot_frame = ttk.Frame(self.content_frame)
        self.plot_frame.pack(side='left', fill='both', expand=True, padx=(0, 2))

        # Control panel
        self.control_frame = ttk.Frame(self.content_frame, width=300)
        self.control_frame.pack(side='right', fill='y')
        self.control_frame.pack_propagate(False)

        # Status bar
        self.status_frame = ttk.Frame(self.main_frame, height=100)
        self.status_frame.pack(fill='x', side='bottom', pady=(2, 0))
        self.status_frame.pack_propagate(False)

    def create_widgets(self):
        """Create all GUI widgets"""
        self.create_toolbar()
        self.create_control_panel()
        self.create_status_bar()

    def create_toolbar(self):
        """Create toolbar widgets"""
        # File operations
        file_frame = ttk.LabelFrame(self.toolbar_frame, text="File", style='Toolbar.TLabelframe')
        file_frame.pack(side='left', padx=2)

        ttk.Button(file_frame, text="📁 Open", style='Toolbar.TButton',
                   command=self.on_open_file).pack(side='left', padx=3)
        ttk.Button(file_frame, text="💾 Save", style='Toolbar.TButton',
                   command=self.on_save_file).pack(side='left', padx=3)

        # Control operations
        control_frame = ttk.LabelFrame(self.toolbar_frame, text="Control", style='Toolbar.TLabelframe')
        control_frame.pack(side='left', padx=2)

        self.run_btn = ttk.Button(control_frame, text="▶ Run", style='Toolbar.TButton',
                                  command=self.on_run_clicked, bootstyle='success')
        self.run_btn.pack(side='left', padx=3)

        ttk.Button(control_frame, text="⏸ Pause", style='Toolbar.TButton',
                   command=self.on_pause_clicked).pack(side='left', padx=3)
        ttk.Button(control_frame, text="⏹ Stop", style='Toolbar.TButton',
                   command=self.on_stop_clicked).pack(side='left', padx=3)

        # Measurements
        measure_frame = ttk.LabelFrame(self.toolbar_frame, text="Measure", style='Toolbar.TLabelframe')
        measure_frame.pack(side='left', padx=2)

        ttk.Button(measure_frame, text="📏 Cursor", style='Toolbar.TButton',
                   command=self.on_cursor_clicked).pack(side='left', padx=3)
        ttk.Button(measure_frame, text="📊 Auto", style='Toolbar.TButton',
                   command=self.on_auto_measure_clicked).pack(side='left', padx=3)

        # Acquisition mode
        acq_frame = ttk.LabelFrame(self.toolbar_frame, text="Acquire", style='Toolbar.TLabelframe')
        acq_frame.pack(side='left', padx=2)

        self.acq_mode_var = ttk.StringVar(value=AcquisitionMode.AUTO_SAMPLE.value)
        acq_combo = ttk.Combobox(acq_frame, textvariable=self.acq_mode_var, width=12,
                                 values=[mode.value for mode in AcquisitionMode],
                                 state="readonly", font=('Arial', 10))
        acq_combo.pack(side='left', padx=3, pady=2)

        # Connection status
        status_frame = ttk.Frame(self.toolbar_frame)
        status_frame.pack(side='right', padx=10)

        self.connection_label = ttk.Label(status_frame, text="● Disconnected",
                                          foreground='red', font=('Arial', 11, 'bold'))
        self.connection_label.pack(pady=5)

    def create_control_panel(self):
        """Create right-side control panel"""
        # Channel controls
        self.create_channel_controls()

        # Time controls
        self.create_time_controls()

        # Trigger controls
        self.create_trigger_controls()

    def create_channel_controls(self):
        """Create channel control widgets"""
        ch_header = ttk.LabelFrame(self.control_frame, text="Channel Control", padding=10)
        ch_header.pack(fill='x', padx=5, pady=5)

        self.channel_widgets = {}

        for i, (ch_name, ch_config) in enumerate(self.controller.model.channels.items()):
            ch_frame = ttk.LabelFrame(ch_header, text=ch_name, padding=5)
            ch_frame.pack(fill='x', pady=2)

            # Top row: Enable, color indicator, scale
            top_row = ttk.Frame(ch_frame)
            top_row.pack(fill='x')

            # Enable checkbox
            enable_var = ttk.BooleanVar(value=ch_config.enabled)
            enable_cb = ttk.Checkbutton(top_row, variable=enable_var,
                                        command=lambda ch=ch_name, var=enable_var:
                                        self.on_channel_enabled_changed(ch, var.get()))
            enable_cb.pack(side='left')

            # Color indicator
            color_label = ttk.Label(top_row, text="●", foreground=ch_config.color,
                                    font=('Arial', 12, 'bold'))
            color_label.pack(side='left', padx=(2, 5))

            # Scale selection
            scale_var = ttk.StringVar(value=ch_config.scale)
            scale_combo = ttk.Combobox(top_row, textvariable=scale_var, width=8,
                                       values=["1mV", "2mV", "5mV", "10mV", "20mV", "50mV",
                                               "100mV", "200mV", "500mV", "1V", "2V", "5V"],
                                       state="readonly", font=('Arial', 8))
            scale_combo.pack(side='right')
            scale_combo.bind("<<ComboboxSelected>>",
                             lambda e, ch=ch_name, var=scale_var:
                             self.on_channel_scale_changed(ch, var.get()))

            # Bottom row: Coupling
            bottom_row = ttk.Frame(ch_frame)
            bottom_row.pack(fill='x', pady=(5, 0))

            coupling_var = ttk.StringVar(value=ch_config.coupling.value)
            coupling_combo = ttk.Combobox(bottom_row, textvariable=coupling_var, width=6,
                                          values=[coupling.value for coupling in ChannelCoupling],
                                          state="readonly", font=('Arial', 8))
            coupling_combo.pack(side='right')
            coupling_combo.bind("<<ComboboxSelected>>",
                                lambda e, ch=ch_name, var=coupling_var:
                                self.on_channel_coupling_changed(ch, var.get()))

            # Store widget references
            self.channel_widgets[ch_name] = {
                'enable_var': enable_var,
                'enable_cb': enable_cb,
                'color_label': color_label,
                'scale_var': scale_var,
                'scale_combo': scale_combo,
                'coupling_var': coupling_var,
                'coupling_combo': coupling_combo
            }

    def create_time_controls(self):
        """Create timebase control widgets"""
        time_frame = ttk.LabelFrame(self.control_frame, text="Timebase", padding=10)
        time_frame.pack(fill='x', padx=5, pady=5)

        # Time scale
        ttk.Label(time_frame, text="Scale:").pack(anchor='w')
        self.time_scale_var = ttk.StringVar(value="1ms")
        time_scale_combo = ttk.Combobox(time_frame, textvariable=self.time_scale_var, width=15,
                                        values=["1ns", "2ns", "5ns", "10ns", "20ns", "50ns",
                                                "100ns", "200ns", "500ns", "1us", "2us", "5us",
                                                "10us", "50us", "100us", "1ms", "10ms", "100ms"],
                                        state="readonly")
        time_scale_combo.pack(fill='x', pady=2)

        # Sample rate
        ttk.Label(time_frame, text="Sample Rate:").pack(anchor='w', pady=(10, 0))
        self.sample_rate_var = ttk.StringVar()
        self.sample_rate_combo = ttk.Combobox(time_frame, textvariable=self.sample_rate_var,
                                              width=15, state="readonly")
        self.sample_rate_combo.pack(fill='x', pady=2)
        self.sample_rate_combo.bind("<<ComboboxSelected>>", self.on_sample_rate_changed)

        # Position control
        ttk.Label(time_frame, text="Position:").pack(anchor='w', pady=(10, 0))
        self.time_pos_var = ttk.DoubleVar()
        time_pos_scale = ttk.Scale(time_frame, from_=-50, to=50, orient='horizontal',
                                   variable=self.time_pos_var)
        time_pos_scale.pack(fill='x', pady=2)

    def create_trigger_controls(self):
        """Create trigger control widgets"""
        trigger_frame = ttk.LabelFrame(self.control_frame, text="Trigger", padding=10)
        trigger_frame.pack(fill='x', padx=5, pady=5)

        # Trigger mode
        ttk.Label(trigger_frame, text="Mode:").pack(anchor='w')
        self.trigger_mode_var = ttk.StringVar(value=TriggerMode.AUTO.value)
        mode_combo = ttk.Combobox(trigger_frame, textvariable=self.trigger_mode_var,
                                  values=[mode.value for mode in TriggerMode],
                                  state="readonly", width=15)
        mode_combo.pack(fill='x', pady=2)
        mode_combo.bind("<<ComboboxSelected>>", self.on_trigger_mode_changed)

        # Trigger source
        ttk.Label(trigger_frame, text="Source:").pack(anchor='w', pady=(10, 0))
        self.trigger_source_var = ttk.StringVar(value="CH1")
        source_combo = ttk.Combobox(trigger_frame, textvariable=self.trigger_source_var,
                                    values=["CH1", "CH2", "CH3", "CH4", "EXT"],
                                    state="readonly", width=15)
        source_combo.pack(fill='x', pady=2)
        source_combo.bind("<<ComboboxSelected>>", self.on_trigger_source_changed)

        # Trigger edge
        ttk.Label(trigger_frame, text="Edge:").pack(anchor='w', pady=(10, 0))
        self.trigger_edge_var = ttk.StringVar(value=TriggerEdge.RISE.value)
        edge_combo = ttk.Combobox(trigger_frame, textvariable=self.trigger_edge_var,
                                  values=[edge.value for edge in TriggerEdge],
                                  state="readonly", width=15)
        edge_combo.pack(fill='x', pady=2)
        edge_combo.bind("<<ComboboxSelected>>", self.on_trigger_edge_changed)

        # Trigger level
        ttk.Label(trigger_frame, text="Level:").pack(anchor='w', pady=(10, 0))
        level_frame = ttk.Frame(trigger_frame)
        level_frame.pack(fill='x', pady=2)

        self.trigger_level_var = ttk.DoubleVar(value=0.0)
        level_scale = ttk.Scale(level_frame, from_=-5, to=5, orient='horizontal',
                                variable=self.trigger_level_var,
                                command=self.on_trigger_level_changed)
        level_scale.pack(side='left', fill='x', expand=True)

        self.trigger_level_label = ttk.Label(level_frame, text="0.000 V", width=8)
        self.trigger_level_label.pack(side='right')

        # Force trigger button
        ttk.Button(trigger_frame, text="Force",
                   command=self.on_force_trigger_clicked).pack(pady=(10, 0))

    def create_status_bar(self):
        """Create status bar with measurements"""
        meas_frame = ttk.Frame(self.status_frame)
        meas_frame.pack(fill='both', expand=True, padx=5, pady=5)

        self.measurement_labels = {}

        for i, ch_name in enumerate(['CH1', 'CH2', 'CH3', 'CH4']):
            ch_frame = ttk.LabelFrame(meas_frame, text=ch_name, padding=5)
            ch_frame.grid(row=0, column=i, padx=2, sticky='ew')

            self.measurement_labels[ch_name] = {}

            # Frequency
            freq_frame = ttk.Frame(ch_frame)
            freq_frame.pack(fill='x')
            ttk.Label(freq_frame, text="F=", font=('Arial', 8)).pack(side='left')
            self.measurement_labels[ch_name]['freq'] = ttk.Label(freq_frame, text="0.000 kHz",
                                                                 font=('Courier', 8))
            self.measurement_labels[ch_name]['freq'].pack(side='left')

            # Min voltage
            vmin_frame = ttk.Frame(ch_frame)
            vmin_frame.pack(fill='x')
            ttk.Label(vmin_frame, text="Vmin=", font=('Arial', 8)).pack(side='left')
            self.measurement_labels[ch_name]['vmin'] = ttk.Label(vmin_frame, text="0.000V",
                                                                 font=('Courier', 8))
            self.measurement_labels[ch_name]['vmin'].pack(side='left')

            # Peak-to-peak
            vpp_frame = ttk.Frame(ch_frame)
            vpp_frame.pack(fill='x')
            ttk.Label(vpp_frame, text="Vpp=", font=('Arial', 8)).pack(side='left')
            self.measurement_labels[ch_name]['vpp'] = ttk.Label(vpp_frame, text="0.000 V",
                                                                font=('Courier', 8))
            self.measurement_labels[ch_name]['vpp'].pack(side='left')

        # Configure grid weights
        for i in range(4):
            meas_frame.columnconfigure(i, weight=1)

    def setup_plot(self):
        """Setup matplotlib plot"""
        # Initialize frame count for auto-scaling
        self.frame_count = 0  # Thêm dòng này

        # Create figure with dark theme
        self.fig = Figure(figsize=(12, 8), dpi=100, facecolor='#1e1e1e')
        self.ax = self.fig.add_subplot(111, facecolor='#1e1e1e')

        # Configure plot appearance
        self.ax.set_facecolor('#1e1e1e')
        self.ax.tick_params(colors='white', labelsize=8)
        for spine in self.ax.spines.values():
            spine.set_color('white')

        # Grid
        self.ax.grid(True, color='#404040', linestyle='-', alpha=0.3)
        self.ax.set_axisbelow(True)

        # Labels
        self.ax.set_xlabel('Time', color='white', fontsize=10)
        self.ax.set_ylabel('Voltage', color='white', fontsize=10)

        # Create canvas
        self.canvas = FigureCanvasTkAgg(self.fig, self.plot_frame)
        self.canvas.draw()
        self.canvas.get_tk_widget().pack(fill='both', expand=True)

        # Initialize channel lines
        self.channel_lines = {}
        for ch_name, ch_config in self.controller.model.channels.items():
            line, = self.ax.plot([], [], color=ch_config.color,
                                 linewidth=1.5, label=ch_name, alpha=0.9)
            self.channel_lines[ch_name] = line

        # Set initial limits
        # --- Sửa phần này: set_xlim theo timebase ---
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
            scale_val = 1e-3  # Default 1ms

        total_time = scale_val * 10  # 10 division
        self.ax.set_xlim(0, total_time/2)
        #self.ax.set_xlim(-total_time/2, total_time/2)
        self.ax.set_ylim(-5, 5)

        # Add trigger indicator
        self.trigger_line = self.ax.axhline(y=0, color='yellow', linestyle='--',
                                            alpha=0.7, linewidth=1)

    def start_plot_animation(self):
        """Start plot animation"""
        self.anim = FuncAnimation(
            self.fig,
            self.update_plot,
            interval=50,
            blit=True,
            cache_frame_data=False
        )

    def update_plot(self, frame):
        """Update plot with new data"""
        artists = []

        try:
            # Update trigger level line
            level = self.trigger_level_var.get()
            self.trigger_line.set_ydata([level, level])
            artists.append(self.trigger_line)

            # Update each enabled channel
            for ch_name, ch_config in self.controller.model.channels.items():
                if ch_config.enabled:
                    time_data, voltage_data = self.controller.model.get_channel_data(ch_name)
                    if len(time_data) > 0:
                        self.channel_lines[ch_name].set_data(time_data, voltage_data)
                        artists.append(self.channel_lines[ch_name])

            # Auto-scale Y only every 20 frames
            self.frame_count += 1
            if self.frame_count % 20 == 0:
                self.auto_scale_y_view()  # Đổi tên hàm, chỉ auto-scale Y

            # Update measurements every 10 frames
            if self.frame_count % 10 == 0:
                self.controller.calculate_measurements()

        except Exception as e:
            print(f"Plot update error: {e}")

        return artists
    
    def auto_scale_y_view(self):
        """Auto-scale the Y axis only, keep X axis fixed by scale"""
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

    def auto_scale_view(self):
        """Auto-scale the view based on visible data"""
        try:
            # Find data bounds from enabled channels
            all_time_data = np.array([])
            all_voltage_data = np.array([])

            for ch_name, ch_config in self.controller.model.channels.items():
                if ch_config.enabled:
                    time_data, voltage_data = self.controller.model.get_channel_data(ch_name)
                    if len(time_data) > 0:
                        all_time_data = np.concatenate((all_time_data, time_data))
                        all_voltage_data = np.concatenate((all_voltage_data, voltage_data))

            if all_time_data.size > 0 and all_voltage_data.size > 0:
                time_min, time_max = np.min(all_time_data), np.max(all_time_data)
                volt_min, volt_max = np.min(all_voltage_data), np.max(all_voltage_data)

                # Add margins
                time_margin = max((time_max - time_min) * 0.05, 1e-9)  # Ensure minimum margin
                volt_margin = max((volt_max - volt_min) * 0.1, 0.1)  # Ensure minimum margin

                self.ax.set_xlim(time_min - time_margin, time_max + time_margin)
                self.ax.set_ylim(volt_min - volt_margin, volt_max + volt_margin)

                # Redraw canvas
                self.canvas.draw_idle()

        except Exception as e:
            print(f"Auto-scale error: {e}")

    # Event handlers
    def on_run_clicked(self):
        """Handle run button click"""
        if self.controller.model.device_state == DeviceState.RUNNING:
            self.controller.pause_acquisition()
        else:
            self.controller.start_acquisition()

    def on_pause_clicked(self):
        """Handle pause button click"""
        self.controller.pause_acquisition()

    def on_stop_clicked(self):
        """Handle stop button click"""
        self.controller.stop_acquisition()

    def on_channel_enabled_changed(self, channel: str, enabled: bool):
        """Handle channel enable/disable"""
        self.controller.update_channel_enabled(channel, enabled)

    def on_channel_scale_changed(self, channel: str, scale: str):
        """Handle channel scale change"""
        self.controller.update_channel_scale(channel, scale)

    def on_channel_coupling_changed(self, channel: str, coupling: str):
        """Handle channel coupling change"""
        coupling_enum = ChannelCoupling(coupling)
        self.controller.update_channel_coupling(channel, coupling_enum)

    def on_trigger_mode_changed(self, event=None):
        """Handle trigger mode change"""
        mode = TriggerMode(self.trigger_mode_var.get())
        self.controller.update_trigger_mode(mode)

    def on_trigger_source_changed(self, event=None):
        """Handle trigger source change"""
        source = self.trigger_source_var.get()
        self.controller.update_trigger_source(source)

    def on_trigger_edge_changed(self, event=None):
        """Handle trigger edge change"""
        edge = TriggerEdge(self.trigger_edge_var.get())
        self.controller.update_trigger_edge(edge)

    def on_trigger_level_changed(self, value):
        """Handle trigger level change"""
        level = float(value)
        self.trigger_level_label.config(text=f"{level:.3f} V")
        self.controller.update_trigger_level(level)

    def on_sample_rate_changed(self, event=None):
        """Handle sample rate change"""
        selected_text = self.sample_rate_var.get()
        if hasattr(self, 'sample_rate_map') and selected_text in self.sample_rate_map:
            rate = self.sample_rate_map[selected_text]
            success = self.controller.update_sample_rate(rate)
            if not success:
                print(f"Failed to set sample rate: {rate}")

    def on_force_trigger_clicked(self):
        """Handle force trigger button"""
        self.controller.force_trigger()

    def on_cursor_clicked(self):
        """Handle cursor button"""
        print("Cursor measurements toggled")

    def on_auto_measure_clicked(self):
        """Handle auto measure button"""
        self.controller.calculate_measurements()

    def on_open_file(self):
        """Handle open file"""
        from tkinter import filedialog
        filename = filedialog.askopenfilename(
            title="Open Waveform File",
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")]
        )
        if filename:
            print(f"Opening file: {filename}")

    def on_save_file(self):
        """Handle save file"""
        from tkinter import filedialog
        filename = filedialog.asksaveasfilename(
            title="Save Waveform",
            defaultextension=".csv",
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")]
        )
        if filename:
            success = self.controller.save_data(filename)
            if success:
                messagebox.showinfo("Save Complete", "Waveform data saved successfully!")
            else:
                messagebox.showerror("Save Error", "Failed to save waveform data!")

    def _on_model_changed(self, event_type: str, data: Any):
        """Handle model change notifications"""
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
            labels = self.measurement_labels[channel]
            labels['freq'].config(text=f"{measurement.frequency:.3f} kHz")
            labels['vmin'].config(text=f"{measurement.voltage_min * 1000:.2f}mV")
            labels['vpp'].config(text=f"{measurement.voltage_pp:.3f} V")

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
            self.ax.set_xlim(0, total_time)
            self.canvas.draw_idle()
        except Exception as e:
            print(f"Timebase display update error: {e}")


# ====================== APPLICATION FACTORY ======================

class OscilloscopeApplication:
    """Main application factory and coordinator"""

    def __init__(self):
        self.model = None
        self.controller = None
        self.view = None
        self.root = None

    def create_application(self):
        """Create and configure the complete application"""
        # Create model
        self.model = OscilloscopeModel()

        # Create hardware interface
        hardware = DLLHardwareInterface()

        # Create controller
        self.controller = OscilloscopeController(self.model, hardware)

        # Create GUI
        self.root = ttk.Window(title="Professional Oscilloscope Controller", themename="darkly")
        self.root.geometry("1600x1000")
        self.root.resizable(True, True)
        self.root.minsize(1200, 800)

        # Create view
        self.view = OscilloscopeView(self.root, self.controller)

        return self

    def run(self):
        """Run the application"""
        if not self.root:
            raise RuntimeError("Application not created. Call create_application() first.")

        # Setup cleanup
        def on_closing():
            try:
                print("Application closing...")
                self.controller.cleanup()
                self.root.quit()
                self.root.destroy()
            except Exception as e:
                print(f"Error during closing: {str(e)}")
                self.root.destroy()

        self.root.protocol("WM_DELETE_WINDOW", on_closing)

        # Auto-connect after startup
        self.root.after(1000, self.controller.connect_device)

        # Start the GUI
        self.root.mainloop()


# ====================== MAIN ENTRY POINT ======================

def main():
    """Main application entry point"""
    try:
        # Create and run application
        app = OscilloscopeApplication()  # Set to False for real hardware
        app.create_application()
        app.run()

    except Exception as e:
        print(f"Application error: {str(e)}")
        if 'messagebox' in globals():
            messagebox.showerror("Application Error", f"An error occurred: {str(e)}")
    finally:
        print("Application terminated.")


if __name__ == "__main__":
    print("Starting Professional Oscilloscope Controller (MVC Architecture)...")
    main()