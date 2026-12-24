#pragma once

#include <Arduino.h>

namespace Config {

    // Product identity
    constexpr char PRODUCT_NAME[] = "DriveSense";
    constexpr char FIRMWARE_VERSION[] = "0.2.0";

    // Serial communication
    constexpr uint32_t SERIAL_BAUD = 115200;

    // OLED configuration
    constexpr uint8_t OLED_WIDTH = 128;
    constexpr uint8_t OLED_HEIGHT = 64;
    constexpr uint8_t OLED_ADDRESS = 0x3C;

    constexpr int OLED_SDA = 21;
    constexpr int OLED_SCL = 22;

    constexpr uint32_t I2C_FREQUENCY = 400000;

    // Startup animation
    constexpr uint8_t ANIMATION_FPS = 30;
    constexpr uint32_t FRAME_INTERVAL_MS =
        1000 / ANIMATION_FPS;

    constexpr uint32_t STARTUP_DURATION_MS = 2500;

    // MicroSD configuration
    constexpr int SD_SCK = 18;
    constexpr int SD_MISO = 19;
    constexpr int SD_MOSI = 23;
    constexpr int SD_CS = 13;

    // Telemetry timing
    constexpr uint32_t TELEMETRY_INTERVAL_MS = 1000;
    constexpr uint32_t TELEMETRY_TIMEOUT_MS = 5000;

    // Bluetooth configuration
    constexpr uint32_t BLE_SCAN_DURATION_MS = 5000;
    constexpr uint32_t RECONNECT_INTERVAL_MS = 5000;

    // Storage configuration
    constexpr uint32_t SD_FLUSH_INTERVAL_MS = 5000;

    // Development feature flags
    constexpr bool SIMULATION_MODE = true;
    constexpr bool SECOND_DISPLAY_ENABLED = false;

}