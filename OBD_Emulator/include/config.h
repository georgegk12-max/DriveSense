
#pragma once

#include <stdint.h>

namespace Config {

    constexpr char DEVICE_NAME[] = "DriveSense-OBD";
    constexpr char FIRMWARE_VERSION[] = "0.1.0";

    constexpr uint32_t SERIAL_BAUD = 115200;

    // BLE service
    constexpr char SERVICE_UUID[] =
        "6e400001-b5a3-f393-e0a9-e50e24dcca9e";

    constexpr char WRITE_UUID[] =
        "6e400002-b5a3-f393-e0a9-e50e24dcca9e";

    constexpr char NOTIFY_UUID[] =
        "6e400003-b5a3-f393-e0a9-e50e24dcca9e";

    // Communication
    constexpr uint32_t RESPONSE_DELAY_MS = 50;
    constexpr uint32_t FRAGMENT_DELAY_MS = 20;

    constexpr uint16_t MAX_COMMAND_LENGTH = 64;
    constexpr uint16_t MAX_RESPONSE_LENGTH = 512;
    constexpr uint16_t BLE_CHUNK_SIZE = 20;

    // Vehicle simulation
    constexpr uint32_t SIMULATION_INTERVAL_MS = 100;

    constexpr float AMBIENT_TEMP_C = 20.0f;
    constexpr float NORMAL_COOLANT_TEMP_C = 90.0f;
    constexpr float NORMAL_CHARGING_VOLTAGE = 14.2f;
    constexpr float INITIAL_FUEL_LEVEL_PCT = 75.0f;
    constexpr float INITIAL_ODOMETER_KM = 26000.0f;
}
