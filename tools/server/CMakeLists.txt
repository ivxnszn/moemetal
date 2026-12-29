include_directories(${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_BINARY_DIR})

# server-context containing the core server logic, used by llama-server and CLI

set(TARGET server-context)

add_library(${TARGET} STATIC
    server-chat.cpp
    server-chat.h
    server-task.cpp
    server-task.h
    server-queue.cpp
    server-queue.h
    server-common.cpp
    server-common.h
    server-context.cpp
    server-context.h
    server-tools.cpp
    server-tools.h
)

if (BUILD_SHARED_LIBS)
    set_target_properties(${TARGET} PROPERTIES POSITION_INDEPENDENT_CODE ON)
endif()

target_include_directories(${TARGET} PUBLIC ../mtmd)
target_include_directories(${TARGET} PRIVATE ../omni)
target_include_directories(${TARGET} PRIVATE ../omni/voxcpm2)
target_include_directories(${TARGET} PRIVATE ${CMAKE_SOURCE_DIR})
target_link_libraries(${TARGET} PRIVATE llama-common omni mtmd voxcpm2_runtime ${CMAKE_THREAD_LIBS_INIT})

if (LLAMA_OPENSSL)
    find_package(OpenSSL)
endif()

# llama-tts-server executable (standalone VoxCPM2 TTS HTTP API)

set(TARGET_VOXCPM2 llama-tts-server)

add_executable(${TARGET_VOXCPM2} server-voxcpm2.cpp)
install(TARGETS ${TARGET_VOXCPM2} RUNTIME)

target_link_libraries(${TARGET_VOXCPM2} PRIVATE voxcpm2_runtime llama-common cpp-httplib ${CMAKE_THREAD_LIBS_INIT})
if (LLAMA_OPENSSL AND OpenSSL_FOUND)
    target_link_libraries(${TARGET_VOXCPM2} PRIVATE OpenSSL::SSL OpenSSL::Crypto)
    target_compile_definitions(${TARGET_VOXCPM2} PRIVATE CPPHTTPLIB_OPENSSL_SUPPORT)
endif()
target_compile_features(${TARGET_VOXCPM2} PRIVATE cxx_std_17)
target_include_directories(${TARGET_VOXCPM2} PRIVATE ${CMAKE_SOURCE_DIR})
target_include_directories(${TARGET_VOXCPM2} PRIVATE ${CMAKE_SOURCE_DIR}/vendor/cpp-httplib)
target_include_directories(${TARGET_VOXCPM2} PRIVATE ${CMAKE_SOURCE_DIR}/vendor)

# Minimal OpenAI-compatible server using the current server runtime

file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/ui.h"
    "#pragma once\n"
)

# Source archives carry the release version; untagged/dirty checkouts are development builds.
file(STRINGS "${CMAKE_SOURCE_DIR}/moemetal-version.txt" MOEMETAL_VERSION LIMIT_COUNT 1)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${CMAKE_SOURCE_DIR}/moemetal-version.txt")
if (EXISTS "${CMAKE_SOURCE_DIR}/.git")
    execute_process(COMMAND git describe --tags --exact-match HEAD
        WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}" OUTPUT_VARIABLE MOEMETAL_TAG OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
    execute_process(COMMAND git diff --quiet HEAD WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}" RESULT_VARIABLE MOEMETAL_DIRTY)
    if (NOT MOEMETAL_TAG STREQUAL "v${MOEMETAL_VERSION}" OR NOT MOEMETAL_DIRTY EQUAL 0)
        string(APPEND MOEMETAL_VERSION "-dev")
    endif()
endif()
configure_file(moemetal-version.h.in moemetal-version.h @ONLY)

add_executable(moemetal
    server-update.cpp
    server-les.cpp
    server-les-router.cpp
    server-models.cpp
    server-http.cpp
)
set_target_properties(moemetal PROPERTIES OUTPUT_NAME moemetal INSTALL_RPATH "@loader_path/../lib")

target_link_libraries(moemetal PRIVATE
    server-context
    llama-common
    cpp-httplib
    ${CMAKE_THREAD_LIBS_INIT}
)

target_include_directories(moemetal PRIVATE
    ${CMAKE_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/vendor
    ${CMAKE_CURRENT_BINARY_DIR}
)

target_compile_features(moemetal PRIVATE cxx_std_17)

if (APPLE AND GGML_METAL)
    target_sources(moemetal PRIVATE gpu-keepalive.mm gpu-keepalive.h)
    set_source_files_properties(gpu-keepalive.mm PROPERTIES LANGUAGE CXX COMPILE_OPTIONS "-x;objective-c++;-fobjc-arc")
    target_compile_definitions(moemetal PRIVATE LLAMA_LES_METAL_KEEPALIVE)
    target_link_libraries(moemetal PRIVATE "-framework Foundation" "-framework Metal")
endif()

install(TARGETS moemetal RUNTIME DESTINATION bin COMPONENT moemetal)
install(FILES ${CMAKE_SOURCE_DIR}/configs/moemetal.json ${CMAKE_SOURCE_DIR}/configs/inkling-2-mini.json
    ${CMAKE_SOURCE_DIR}/configs/nemochonk-18gb.json
    DESTINATION share/moemetal COMPONENT moemetal)
install(FILES ${CMAKE_SOURCE_DIR}/tools/moe/experts.py ${CMAKE_SOURCE_DIR}/tools/moe/onboarding.py
    ${CMAKE_SOURCE_DIR}/tools/moe/chat.py
    DESTINATION share/moemetal/tools/moe COMPONENT moemetal)
install(DIRECTORY ${CMAKE_SOURCE_DIR}/gguf-py/gguf
    DESTINATION share/moemetal/gguf-py COMPONENT moemetal
    FILES_MATCHING PATTERN "*.py" PATTERN "__pycache__" EXCLUDE)

install(FILES ${CMAKE_SOURCE_DIR}/LICENSE
    DESTINATION share/moemetal/licenses COMPONENT moemetal)
install(DIRECTORY ${CMAKE_SOURCE_DIR}/licenses/
    DESTINATION share/moemetal/licenses COMPONENT moemetal)
install(FILES ${CMAKE_SOURCE_DIR}/gguf-py/LICENSE
    DESTINATION share/moemetal/licenses
    RENAME LICENSE-gguf-py COMPONENT moemetal)
