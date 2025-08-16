# model.py
import threading

import numpy as np
from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Any, Callable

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

@dataclass
class ChannelConfig:
    name: str
    enabled: bool = True
    color: str = '#00FF00'
    scale: str = '1V'
    offset: float = 0.0
    coupling: ChannelCoupling = ChannelCoupling.DC
    probe_ratio: int = 1
    range_min_mv: int = -24000
    range_max_mv: int = 24000

@dataclass
class TriggerConfig:
    mode: TriggerMode = TriggerMode.AUTO
    source: str = 'CH1'
    level: float = 0.0
    edge: TriggerEdge = TriggerEdge.RISE
    coupling: ChannelCoupling = ChannelCoupling.DC
    hw_mode: int = 0  # TRIGGER_MODE_AUTO
    hw_style: int = 1  # TRIGGER_STYLE_RISE_EDGE
    hw_source: int = 0  # TRIGGER_SOURCE_CH1

@dataclass
class TimebaseConfig:
    scale: str = '1ms'
    position: float = 0.0
    sample_rate: int = 100000000

@dataclass
class MeasurementData:
    frequency: float = 0.0
    voltage_min: float = 0.0
    voltage_max: float = 0.0
    voltage_pp: float = 0.0
    voltage_rms: float = 0.0
    voltage_avg: float = 0.0

@dataclass
class DeviceInfo:
    device_id_0: int = 0
    device_id_1: int = 0
    available: bool = False
    memory_length: int = 0
    supported_sample_rates: List[int] = None

    def __post_init__(self):
        if self.supported_sample_rates is None:
            self.supported_sample_rates = []

class OscilloscopeModel:
    def __init__(self):
        self.max_data_points = 2000
        self.time_data = np.zeros(self.max_data_points, dtype=np.float64)
        self.channel_data = {f'CH{i+1}': np.zeros(self.max_data_points, dtype=np.float64) for i in range(4)}
        self.data_index = 0
        self.data_count = 0
        self.data_lock = threading.Lock()
        self.trigger_point = 0
        
        self.channels = {
            'CH1': ChannelConfig('CH1', True, '#00FF00', '500mV'),
            'CH2': ChannelConfig('CH2', False, '#FFFF00', '1V'),
            'CH3': ChannelConfig('CH3', False, '#FF00FF', '1V'),
            'CH4': ChannelConfig('CH4', False, '#00FFFF', '1V')
        }
        
        self.trigger_config = TriggerConfig()
        self.timebase_config = TimebaseConfig()
        self.acquisition_mode = AcquisitionMode.AUTO_SAMPLE
        self.measurements = {ch: MeasurementData() for ch in self.channels.keys()}
        self.device_state = DeviceState.DISCONNECTED
        self.device_info = DeviceInfo()
        self.observers: List[Callable] = []

    def update_device_info(self, device_info: DeviceInfo):
        self.device_info = device_info
        if device_info.memory_length > 0:
            self.max_data_points = min(int(device_info.memory_length * 1024 // 8), 1000000)
        self.time_data = np.zeros(self.max_data_points, dtype=np.float64)
        self.channel_data = {f'CH{i+1}': np.zeros(self.max_data_points, dtype=np.float64) for i in range(4)}
        self.data_index = 0
        self.data_count = 0

    def add_observer(self, observer: Callable):
        self.observers.append(observer)

    def notify_observers(self, event_type: str, data: Any = None):
        for observer in self.observers:
            try:
                observer(event_type, data)
            except Exception as e:
                print(f"Observer notification error: {e}")

    def update_channel_config(self, channel: str, **kwargs):
        if channel in self.channels:
            for key, value in kwargs.items():
                if hasattr(self.channels[channel], key):
                    setattr(self.channels[channel], key, value)
            self.notify_observers('channel_updated', {'channel': channel, 'config': self.channels[channel]})

    def update_trigger_config(self, **kwargs):
        for key, value in kwargs.items():
            if hasattr(self.trigger_config, key):
                setattr(self.trigger_config, key, value)
        self.notify_observers('trigger_updated', self.trigger_config)

    def update_timebase_config(self, **kwargs):
        for key, value in kwargs.items():
            if hasattr(self.timebase_config, key):
                setattr(self.timebase_config, key, value)
        self.notify_observers('timebase_updated', self.timebase_config)

    def set_device_state(self, state: DeviceState):
        if self.device_state != state:
            self.device_state = state
            self.notify_observers('device_state_changed', state)

    def add_data_point(self, time_array: np.ndarray, channel_data_dict: Dict[str, np.ndarray]):
        with self.data_lock:
            data_length = len(time_array)
            if data_length == 0:
                return

            self.data_index = 0
            self.data_count = min(data_length, self.max_data_points)
            self.time_data[:self.data_count] = time_array[:self.data_count]
            
            for channel, data in channel_data_dict.items():
                if channel in self.channel_data and len(data) >= self.data_count:
                    self.channel_data[channel][:self.data_count] = data[:self.data_count]
            
            self.notify_observers('data_updated', None)

    def get_channel_data(self, channel: str) -> tuple:
        with self.data_lock:
            if self.data_count == 0:
                return np.array([]), np.array([])
            return self.time_data[:self.data_count].copy(), self.channel_data[channel][:self.data_count].copy()

    def get_all_data(self) -> Dict[str, tuple]:
        return {channel: self.get_channel_data(channel) for channel in self.channels.keys()}

    def clear_data(self):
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