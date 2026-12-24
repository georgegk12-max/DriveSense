
#include <Arduino.h>
#include <NimBLEDevice.h>
#include <freertos/FreeRTOS.h>
#include <freertos/semphr.h>

#include <string.h>

#include "config.h"
#include "bluetooth.h"

namespace {

    constexpr char EMULATOR_NAME[] =
        "DriveSense-OBD";

    constexpr char SERVICE_UUID[] =
        "6e400001-b5a3-f393-e0a9-e50e24dcca9e";

    constexpr char WRITE_UUID[] =
        "6e400002-b5a3-f393-e0a9-e50e24dcca9e";

    constexpr char NOTIFY_UUID[] =
        "6e400003-b5a3-f393-e0a9-e50e24dcca9e";

    constexpr uint32_t RESPONSE_TIMEOUT_MS = 3000;
    constexpr size_t MAX_RESPONSE_SIZE = 1024;

    NimBLEScan* scanner = nullptr;
    NimBLEClient* client = nullptr;

    NimBLERemoteCharacteristic* writeChar = nullptr;
    NimBLERemoteCharacteristic* notifyChar = nullptr;

    NimBLEAddress targetAddress;

    Bluetooth::AdapterInfo adapterInfo;

    Bluetooth::ConnectionState state =
        Bluetooth::ConnectionState::Uninitialized;

    SemaphoreHandle_t responseMutex = nullptr;

    bool initialized = false;
    bool targetFound = false;
    bool autoReconnect = false;

    bool waitingForResponse = false;
    bool responseComplete = false;
    bool responseOverflow = false;
    bool timedOut = false;

    char responseBuffer[MAX_RESPONSE_SIZE] = {};
    size_t responseLength = 0;

    uint32_t commandStarted = 0;
    uint32_t lastReconnect = 0;
    uint32_t discoveredDevices = 0;

    const char* lastError = "";

    void setError(const char* message) {
        lastError = message;

        state = Bluetooth::ConnectionState::Error;

        Serial.print("[BLE ERROR] ");
        Serial.println(message);
    }

    void resetBuffer() {
        if (responseMutex == nullptr) {
            return;
        }

        xSemaphoreTake(responseMutex, portMAX_DELAY);

        responseLength = 0;
        responseBuffer[0] = '\0';

        responseComplete = false;
        responseOverflow = false;
        waitingForResponse = false;

        xSemaphoreGive(responseMutex);
    }

    void notificationCallback(
        NimBLERemoteCharacteristic* characteristic,
        uint8_t* data,
        size_t length,
        bool isNotify
    ) {
        (void)characteristic;
        (void)isNotify;

        if (responseMutex == nullptr) {
            return;
        }

        xSemaphoreTake(responseMutex, portMAX_DELAY);

        if (!waitingForResponse || responseComplete) {
            xSemaphoreGive(responseMutex);
            return;
        }

        for (size_t i = 0; i < length; i++) {

            if (responseLength >= MAX_RESPONSE_SIZE - 1) {
                responseOverflow = true;
                waitingForResponse = false;
                break;
            }

            char character = static_cast<char>(data[i]);

            responseBuffer[responseLength++] = character;
            responseBuffer[responseLength] = '\0';

            // ELM-style response completion prompt.
            if (character == '>') {
                responseComplete = true;
                waitingForResponse = false;
                break;
            }
        }

        xSemaphoreGive(responseMutex);
    }

    class ScanCallbacks : public NimBLEScanCallbacks {

        void onResult(
            const NimBLEAdvertisedDevice* device
        ) override {

            discoveredDevices++;

            Serial.println("------------------------");

            Serial.print("[BLE] Device: ");

            if (device->haveName()) {
                Serial.println(device->getName().c_str());
            } else {
                Serial.println("Unknown");
            }

            Serial.print("[BLE] Address: ");
            Serial.println(
                device->getAddress().toString().c_str()
            );

            Serial.print("[BLE] RSSI: ");
            Serial.println(device->getRSSI());

            if (device->haveServiceUUID()) {
                Serial.print("[BLE] Service: ");
                Serial.println(
                    device->getServiceUUID()
                        .toString().c_str()
                );
            }

            // Only select our dedicated emulator.
            // Never automatically select the Vgate.

            if (
                !targetFound &&
                device->haveName() &&
                device->getName() == EMULATOR_NAME &&
                device->isAdvertisingService(
                    NimBLEUUID(SERVICE_UUID)
                )
            ) {
                targetAddress = device->getAddress();

                adapterInfo.name =
                    device->getName().c_str();

                adapterInfo.address =
                    targetAddress.toString().c_str();

                adapterInfo.rssi = device->getRSSI();

                adapterInfo.type =
                    Bluetooth::AdapterType::Emulator;

                targetFound = true;

                Serial.println(
                    "[BLE] Emulator target discovered"
                );
            }
        }
    };

    ScanCallbacks scanCallbacks;

    void releaseClient() {
        writeChar = nullptr;
        notifyChar = nullptr;

        if (client != nullptr) {

            if (client->isConnected()) {
                client->disconnect();
            }

            NimBLEDevice::deleteClient(client);
            client = nullptr;
        }

        resetBuffer();
    }
}

namespace Bluetooth {

    bool begin() {
        if (initialized) {
            return true;
        }

        Serial.println("[BLE] Initializing NimBLE");

        responseMutex = xSemaphoreCreateMutex();

        if (responseMutex == nullptr) {
            setError("Response mutex unavailable");
            return false;
        }

        NimBLEDevice::init("DriveSense");

        scanner = NimBLEDevice::getScan();

        if (scanner == nullptr) {
            vSemaphoreDelete(responseMutex);
            responseMutex = nullptr;

            setError("Scanner unavailable");
            return false;
        }

        scanner->setScanCallbacks(
            &scanCallbacks, false
        );

        scanner->setActiveScan(true);
        scanner->setInterval(100);
        scanner->setWindow(80);

        initialized = true;

        state = ConnectionState::Disconnected;

        Serial.println("[BLE] Initialized");

        return true;
    }

    bool scan() {
        if (!initialized || scanner == nullptr) {
            return false;
        }

        if (isConnected()) {
            return false;
        }

        targetFound = false;
        discoveredDevices = 0;

        adapterInfo = AdapterInfo{};

        state = ConnectionState::Scanning;

        Serial.println("[BLE] Scanning...");

        scanner->clearResults();

        scanner->getResults(
            Config::BLE_SCAN_DURATION_MS,
            false
        );

        Serial.print("[BLE] Devices discovered: ");
        Serial.println(discoveredDevices);

        scanner->clearResults();

        state = ConnectionState::Disconnected;

        if (targetFound) {
            Serial.println("[BLE] Emulator ready");
        } else {
            Serial.println("[BLE] Emulator not found");
        }

        return targetFound;
    }

    bool hasTarget() {
        return targetFound;
    }

    bool connect() {
        if (!initialized || !targetFound) {
            setError("No emulator target selected");
            return false;
        }

        if (isConnected()) {
            return true;
        }

        releaseClient();

        state = ConnectionState::Connecting;

        Serial.print("[BLE] Connecting to ");
        Serial.println(adapterInfo.name);

        client = NimBLEDevice::createClient();

        if (client == nullptr) {
            setError("Client creation failed");
            return false;
        }

        client->setConnectTimeout(5000);

        if (!client->connect(targetAddress)) {
            releaseClient();
            setError("Connection failed");
            return false;
        }

        state = ConnectionState::DiscoveringServices;

        Serial.println("[BLE] Discovering services");

        NimBLERemoteService* service =
            client->getService(
                NimBLEUUID(SERVICE_UUID)
            );

        if (service == nullptr) {
            releaseClient();
            setError("Required service not found");
            return false;
        }

        writeChar = service->getCharacteristic(
            NimBLEUUID(WRITE_UUID)
        );

        notifyChar = service->getCharacteristic(
            NimBLEUUID(NOTIFY_UUID)
        );

        if (
            writeChar == nullptr ||
            notifyChar == nullptr
        ) {
            releaseClient();
            setError("Required characteristics missing");
            return false;
        }

        if (
            !writeChar->canWrite() &&
            !writeChar->canWriteNoResponse()
        ) {
            releaseClient();
            setError("Characteristic is not writable");
            return false;
        }

        if (
            !notifyChar->canNotify() &&
            !notifyChar->canIndicate()
        ) {
            releaseClient();
            setError("Notifications unavailable");
            return false;
        }

        bool useNotifications = notifyChar->canNotify();

        if (!notifyChar->subscribe(
            useNotifications,
            notificationCallback
        )) {
            releaseClient();
            setError("Subscription failed");
            return false;
        }

        adapterInfo.serviceUUID = SERVICE_UUID;
        adapterInfo.writeUUID = WRITE_UUID;
        adapterInfo.notifyUUID = NOTIFY_UUID;

        timedOut = false;
        lastError = "";

        state = ConnectionState::Connected;

        Serial.println("[BLE] Connection established");

        return true;
    }

    void disconnect() {
        autoReconnect = false;

        releaseClient();

        state = initialized
            ? ConnectionState::Disconnected
            : ConnectionState::Uninitialized;

        Serial.println("[BLE] Disconnected");
    }

    bool isConnected() {
        return client != nullptr &&
               client->isConnected();
    }

    bool sendCommand(const char* command) {

        if (
            !isConnected() ||
            writeChar == nullptr ||
            command == nullptr
        ) {
            return false;
        }

        // This implementation is emulator-only.

        if (adapterInfo.type != AdapterType::Emulator) {
            setError("Vehicle transmission disabled");
            return false;
        }

        size_t length = strlen(command);

        if (length == 0 || length > 16) {
            return false;
        }

        xSemaphoreTake(responseMutex, portMAX_DELAY);

        if (waitingForResponse || responseComplete) {
            xSemaphoreGive(responseMutex);
            return false;
        }

        responseLength = 0;
        responseBuffer[0] = '\0';

        responseOverflow = false;
        responseComplete = false;
        waitingForResponse = true;

        xSemaphoreGive(responseMutex);

        timedOut = false;

        String message = command;

        if (!message.endsWith("\r")) {
            message += "\r";
        }

        commandStarted = millis();

        state = ConnectionState::WaitingForResponse;

        Serial.print("[BLE TX] ");
        Serial.println(command);

        bool useWriteResponse = writeChar->canWrite();

        bool success = writeChar->writeValue(
            reinterpret_cast<const uint8_t*>(
                message.c_str()
            ),
            message.length(),
            useWriteResponse
        );

        if (!success) {
            resetBuffer();
            releaseClient();
            setError("Command transmission failed");
            return false;
        }

        return true;
    }

    bool responseAvailable() {
        if (responseMutex == nullptr) {
            return false;
        }

        xSemaphoreTake(responseMutex, portMAX_DELAY);

        bool available = responseComplete;

        xSemaphoreGive(responseMutex);

        return available;
    }

    String readResponse() {
        if (responseMutex == nullptr) {
            return "";
        }

        xSemaphoreTake(responseMutex, portMAX_DELAY);

        String response;

        if (responseComplete) {
            response = responseBuffer;

            responseLength = 0;
            responseBuffer[0] = '\0';

            responseComplete = false;
            waitingForResponse = false;
        }

        xSemaphoreGive(responseMutex);

        if (response.length() > 0) {

            state = isConnected()
                ? ConnectionState::Connected
                : ConnectionState::Disconnected;

            Serial.print("[BLE RX] ");
            Serial.println(response);
        }

        return response;
    }

    void clearResponse() {
        resetBuffer();

        timedOut = false;

        if (isConnected()) {
            state = ConnectionState::Connected;
        }
    }

    bool hasTimedOut() {
        return timedOut;
    }

    ConnectionState getState() {
        return state;
    }

    AdapterInfo getAdapterInfo() {
        return adapterInfo;
    }

    const char* getLastError() {
        return lastError;
    }

    const char* getStateName() {

        switch (state) {

            case ConnectionState::Uninitialized:
                return "Uninitialized";

            case ConnectionState::Disconnected:
                return "Disconnected";

            case ConnectionState::Scanning:
                return "Scanning";

            case ConnectionState::Connecting:
                return "Connecting";

            case ConnectionState::DiscoveringServices:
                return "Discovering services";

            case ConnectionState::Connected:
                return "Connected";

            case ConnectionState::WaitingForResponse:
                return "Waiting for response";

            case ConnectionState::Error:
                return "Error";

            default:
                return "Unknown";
        }
    }

    void setAutoReconnect(bool enabled) {
        autoReconnect = enabled;
        lastReconnect = millis();
    }

    void update() {

        if (!initialized) {
            return;
        }

        if (
            client != nullptr &&
            !client->isConnected()
        ) {
            releaseClient();

            state = ConnectionState::Disconnected;

            Serial.println("[BLE] Connection lost");
        }

        if (isConnected()) {

            xSemaphoreTake(
                responseMutex, portMAX_DELAY
            );

            bool overflow = responseOverflow;

            bool timeout =
                waitingForResponse &&
                millis() - commandStarted >=
                    RESPONSE_TIMEOUT_MS;

            xSemaphoreGive(responseMutex);

            if (overflow) {
                releaseClient();
                setError("Response buffer overflow");
            }

            else if (timeout) {
                timedOut = true;

                // Disconnect to prevent a late response
                // from contaminating the next request.

                releaseClient();

                setError("Response timeout");
            }
        }

        if (
            autoReconnect &&
            !isConnected() &&
            millis() - lastReconnect >=
                Config::RECONNECT_INTERVAL_MS
        ) {
            lastReconnect = millis();

            Serial.println("[BLE] Reconnecting");

            if (scan()) {
                connect();
            }

            lastReconnect = millis();
        }
    }
}
