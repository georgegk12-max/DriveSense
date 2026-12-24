
#pragma once

#include <stdint.h>
#include "telemetry.h"

namespace OBD {

    enum class DecodeResult : uint8_t {
        Success,
        NoData,
        InvalidResponse,
        UnexpectedPID,
        UnsupportedPID,
        AdapterError
    };

    DecodeResult decodeResponse(
        uint8_t expectedPID,
        const char* response,
        Telemetry& telemetry,
        uint32_t timestampMs
    );

    DecodeResult decodeAdapterVoltage(
        const char* response,
        Telemetry& telemetry,
        uint32_t timestampMs
    );

    const char* resultToString(
        DecodeResult result
    );
}
