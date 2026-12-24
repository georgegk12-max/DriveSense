
#pragma once

#include <Arduino.h>

namespace Bluetooth {

    enum class ConnectionState : uint8_t {
        Uninitialized,
        Disconnected,
        Scanning,
        Connecting,
        DiscoveringServices,
        Connected,
        WaitingForResponse,
        Error
    };

    enum class AdapterType : uint8_t {
        Unknown,
        Emulator,
        Vgate
    };

    struct AdapterInfo {
        String name;
        String address;
        String serviceUUID;
        String writeUUID;
        String notifyUUID;

        int rssi = 0;

        AdapterType type = AdapterType::Unknown;
    };

    // Initialization
    bool begin();

    // Device discovery
    bool scan();
    bool hasTarget();

    // Connection management
    bool connect();
    void disconnect();
    bool isConnected();

    // Command transmission
    bool sendCommand(const char* command);

    // Response handling
    bool responseAvailable();
    String readResponse();
    void clearResponse();
    bool hasTimedOut();

    // Connection information
    ConnectionState getState();
    AdapterInfo getAdapterInfo();

    const char* getStateName();
    const char* getLastError();

    // Automatic connection recovery
    void setAutoReconnect(bool enabled);

    // Periodic Bluetooth maintenance
    void update();
}
