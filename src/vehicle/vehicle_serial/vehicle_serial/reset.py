"""Restart ESP32 application firmware through the serial reset lines."""
import time


def hard_reset(device):
    """Keep the boot pin released and pulse EN, including native USB-JTAG.

    Timing follows Espressif esptool's HardReset(uses_usb=True), rather
    than its bootloader-entry sequence. Opening USB alone is not a reset.
    """
    device.dtr = False
    device.rts = True
    time.sleep(.2)
    device.rts = False
    time.sleep(.2)
