# controller.py
import ctypes
import threading
import time
import os
import sys
import numpy as np
import csv
from datetime import datetime
from abc import ABC, abstractmethod
from typing import List, Optional, Dict
from model import *

# SDK Constants
TRIGGER_MODE_AUTO = 0
TRIGGER_STYLE_RISE_EDGE = 0x0001
TRIGGER_SOURCE_CH1 = 0
CAPTURE_CH1 = 0x0001
CAPTURE_CH2 = 0x0002
CAPTURE_CH3 = 0x0004
CAPTURE_CH4 = 0x0008


class HardwareInterface(ABC):
    @abstractmethod
    def initialize(self) -> bool: pass

    @abstractmethod
    def connect(self) -> bool: pass

    @abstractmethod
    def disconnect(self) -> bool: pass

    @abstractmethod
    def is_available(self) -> bool: pass

    @abstractmethod
    def get_device_info(self) -> DeviceInfo: pass

    @abstractmethod
    def set_sample_rate(self, rate: int) -> bool: pass

    @abstractmethod
    def get_supported_sample_rates(self) -> List[int]: pass

    @abstractmethod
    def start_capture(self, length_kb: int, capture_channels: int) -> bool: pass

    @abstractmethod
    def is_data_ready(self) -> bool: pass

    @abstractmethod
    def read_channel_data(self, channel: str) -> np.array: pass

    @abstractmethod
    def cleanup(self): pass


class DLLHardwareInterface(HardwareInterface):
    def __init__(self, dll_path: str = "E:\\Debug"):
        self.dll_path = dll_path
        self.mdll = None
        self.initialized = False
        self.current_sample_rate = 100000000

    def initialize(self) -> bool:
        try:
            if hasattr(os, 'add_dll_directory'):
                os.add_dll_directory(self.dll_path)

            if sys.maxsize > 2 ** 32:
                self.mdll = ctypes.WinDLL(os.path.join(self.dll_path, "vmmso.dll"))
            else:
                self.mdll = ctypes.CDLL(os.path.join(self.dll_path, "vmmso.dll"))

            self._setup_dll_functions()
            result = self.fInitDll(1, 0)
            self.initialized = (result == 1)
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


class DebugLogger:
    """Class để xử lý debug logging"""

    def __init__(self):
        self.enabled = False
        self.debug_dir = "debug_data"
        self.sequence_number = 0

        # Tạo thư mục debug nếu chưa có
        if not os.path.exists(self.debug_dir):
            os.makedirs(self.debug_dir)

    def enable_logging(self):
        """Bật debug logging"""
        self.enabled = True
        print("Debug logging enabled")

    def disable_logging(self):
        """Tắt debug logging"""
        self.enabled = False
        print("Debug logging disabled")

    def is_enabled(self):
        """Kiểm tra debug logging có được bật không"""
        return self.enabled

    def log_capture_data(self, time_data: np.ndarray, channel_data_dict: Dict[str, np.ndarray]):
        """Log dữ liệu capture vào file CSV"""
        if not self.enabled or len(time_data) == 0:
            return

        try:
            # Tạo tên file với timestamp và sequence number
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"{self.debug_dir}/capture_{timestamp}_{self.sequence_number:04d}.csv"

            with open(filename, 'w', newline='', encoding='utf-8') as csvfile:
                writer = csv.writer(csvfile)

                # Ghi header
                headers = ['Time']
                data_arrays = [time_data]

                # Chỉ ghi CH1 và CH2 để tiết kiệm tài nguyên
                for ch_name in ['CH1', 'CH2']:
                    if ch_name in channel_data_dict and len(channel_data_dict[ch_name]) > 0:
                        headers.append(ch_name)
                        data_arrays.append(channel_data_dict[ch_name])
                    else:
                        headers.append(ch_name)
                        data_arrays.append(np.zeros_like(time_data))

                writer.writerow(headers)

                # Ghi dữ liệu
                for i in range(len(time_data)):
                    row = [data_arrays[j][i] for j in range(len(data_arrays))]
                    writer.writerow(row)

                # Ghi thông tin metadata
                writer.writerow([])  # Dòng trống
                writer.writerow(['# Metadata'])
                writer.writerow([f'# Timestamp: {datetime.now()}'])
                writer.writerow([f'# Sequence: {self.sequence_number}'])
                writer.writerow([f'# Data points: {len(time_data)}'])
                writer.writerow(
                    [f'# Sample rate: {1.0 / np.mean(np.diff(time_data)) if len(time_data) > 1 else 0:.2f} Hz'])

                self.sequence_number += 1
                print(f"Debug data saved: {filename} ({len(time_data)} points)")

        except Exception as e:
            print(f"Error saving debug data: {e}")


class OscilloscopeController:
    def __init__(self, model: OscilloscopeModel, hardware: HardwareInterface):
        self.model = model
        self.hardware = hardware
        self.view = None
        self.capture_length = 0
        self.capture_channels = 0
        self.data_thread = None
        self.running = False
        self.hardware.initialize()

        # Thêm debug logger
        self.debug_logger = DebugLogger()

    def set_view(self, view):
        self.view = view

    def connect_device(self) -> bool:
        try:
            if not self.hardware.initialized:
                if not self.hardware.initialize():
                    return False

            if self.hardware.connect():
                device_info = self.hardware.get_device_info()
                self.model.update_device_info(device_info)
                self.model.set_device_state(DeviceState.CONNECTED)

                if device_info.supported_sample_rates:
                    sample_rate = device_info.supported_sample_rates[-1]
                    self.update_sample_rate(sample_rate)
                return True
            else:
                self.model.set_device_state(DeviceState.DISCONNECTED)
                return False
        except Exception as e:
            print(f"Connection error: {e}")
            self.model.set_device_state(DeviceState.DISCONNECTED)
            return False

    def start_acquisition(self):
        if self.data_thread and self.data_thread.is_alive():
            self.running = False
            self.data_thread.join(timeout=1.0)

        if self.model.device_state != DeviceState.CONNECTED:
            if not self.connect_device():
                return

        self.model.clear_data()

        if hasattr(self.hardware, 'fAbortCapture'):
            try:
                self.hardware.fAbortCapture()
            except:
                pass

        if hasattr(self.hardware, 'fSetTriggerMode'):
            try:
                self.hardware.fSetTriggerMode(TRIGGER_MODE_AUTO)
            except:
                pass

        memory_kb = self.model.device_info.memory_length
        self.capture_length = min(memory_kb, 1024)
        self.capture_channels = CAPTURE_CH1 | CAPTURE_CH2

        if self.hardware.start_capture(self.capture_length, self.capture_channels):
            self.running = True
            self.model.set_device_state(DeviceState.RUNNING)
            self.data_thread = threading.Thread(target=self._data_read_loop, daemon=True)
            self.data_thread.start()

    def _data_read_loop(self):
        while self.running:
            try:
                if self.hardware.is_data_ready():
                    sample_rate = self.model.timebase_config.sample_rate
                    trigger_idx = self.hardware.get_trigger_point()
                    total_points = self.hardware.get_capture_size() // 8

                    if total_points > 0 and 0 <= trigger_idx < total_points:
                        time_data = (np.arange(total_points) - trigger_idx) / sample_rate
                        channel_data_dict = {}

                        for ch_name, config in self.model.channels.items():
                            if config.enabled and ch_name in ['CH1', 'CH2']:
                                data = self.hardware.read_channel_data(ch_name)
                                if data.size > 0:
                                    channel_data_dict[ch_name] = data

                        if channel_data_dict:
                            # Log debug data trước khi update model
                            self.debug_logger.log_capture_data(time_data, channel_data_dict)

                            self.model.add_data_point(time_data, channel_data_dict)
                            self.hardware.start_capture(self.capture_length, self.capture_channels)

                time.sleep(0.01)
            except Exception as e:
                print(f"Data read error: {e}")
                break

    def stop_acquisition(self):
        self.running = False
        if self.data_thread:
            self.data_thread.join(timeout=1.0)
        self.model.set_device_state(DeviceState.STOPPED)
        self.model.clear_data()

    def pause_acquisition(self):
        self.running = False
        self.model.set_device_state(DeviceState.PAUSED)

    def update_channel_enabled(self, channel: str, enabled: bool):
        self.model.update_channel_config(channel, enabled=enabled)

    def update_channel_scale(self, channel: str, scale: str):
        self.model.update_channel_config(channel, scale=scale)

    def update_channel_coupling(self, channel: str, coupling: ChannelCoupling):
        self.model.update_channel_config(channel, coupling=coupling)

    def update_trigger_mode(self, mode: TriggerMode):
        self.model.update_trigger_config(mode=mode)

    def update_trigger_level(self, level: float):
        self.model.update_trigger_config(level=level)

    def update_trigger_source(self, source: str):
        self.model.update_trigger_config(source=source)

    def update_trigger_edge(self, edge: TriggerEdge):
        self.model.update_trigger_config(edge=edge)

    def update_sample_rate(self, rate: int) -> bool:
        if self.running:
            self.stop_acquisition()
            self.start_acquisition()

        if self.hardware.set_sample_rate(rate):
            time_per_point = 1.0 / rate
            time_scale = time_per_point * self.model.max_data_points / 10
            scale_str = self._format_time_scale(time_scale)

            self.model.update_timebase_config(
                sample_rate=rate,
                scale=scale_str
            )
            return True
        return False

    def _format_time_scale(self, seconds: float) -> str:
        if seconds >= 1:
            return f"{seconds:.1f}s"
        elif seconds >= 0.001:
            return f"{seconds * 1000:.1f}ms"
        elif seconds >= 0.000001:
            return f"{seconds * 1e6:.1f}us"
        else:
            return f"{seconds * 1e9:.1f}ns"

    def force_trigger(self):
        print("Force trigger activated")

    def save_data(self, filename: str) -> bool:
        try:
            all_data = self.model.get_all_data()
            if not any(len(data[0]) > 0 for data in all_data.values()):
                return False

            time_data = None
            for channel_data in all_data.values():
                if len(channel_data[0]) > 0:
                    time_data = channel_data[0]
                    break

            if time_data is None: return False

            data_matrix = [time_data]
            header = ["Time"]

            for ch_name in ['CH1', 'CH2', 'CH3', 'CH4']:
                if len(all_data[ch_name][1]) > 0:
                    data_matrix.append(all_data[ch_name][1])
                else:
                    data_matrix.append(np.zeros_like(time_data))
                header.append(ch_name)

            data_array = np.column_stack(data_matrix)
            np.savetxt(filename, data_array, delimiter=",", header=",".join(header), comments='')
            return True
        except Exception as e:
            print(f"Save error: {e}")
            return False

    def calculate_measurements(self):
        for channel, config in self.model.channels.items():
            if config.enabled:
                self.model.calculate_measurements(channel)

    # Thêm các phương thức cho debug logging
    def toggle_debug_logging(self):
        """Toggle debug logging on/off"""
        if self.debug_logger.is_enabled():
            self.debug_logger.disable_logging()
            return False
        else:
            self.debug_logger.enable_logging()
            return True

    def is_debug_logging_enabled(self):
        """Kiểm tra trạng thái debug logging"""
        return self.debug_logger.is_enabled()

    def cleanup(self):
        try:
            if self.hardware.initialized and hasattr(self.hardware, 'fFinishDll'):
                self.hardware.fFinishDll()
                self.hardware.initialized = False
        except Exception as e:
            print(f"Cleanup error: {e}")