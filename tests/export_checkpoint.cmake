# Exporter behaviour on the ORIGINAL trained checkpoint (state schema 1, written before the
# observation layout was standardised). Inputs: EXPORTER, PLAY, CHECKPOINT, OUT.
get_filename_component(dir "${OUT}" DIRECTORY)
file(MAKE_DIRECTORY "${dir}")
file(REMOVE "${OUT}" "${dir}/legacy2.bin")
set(ENV{DISPLAY} "")

file(SHA256 "${CHECKPOINT}" sha_before)
file(TIMESTAMP "${CHECKPOINT}" mtime_before "%s")

# 1. Default: rejected, nothing written.
execute_process(COMMAND ${EXPORTER} ${CHECKPOINT} ${OUT} RESULT_VARIABLE rc OUTPUT_VARIABLE out ERROR_VARIABLE err)
if(rc EQUAL 0 OR EXISTS "${OUT}")
    message(FATAL_ERROR "exporter accepted a schema-1 checkpoint without --allow-legacy-schema")
endif()
if(NOT err MATCHES "state schema 1")
    message(FATAL_ERROR "exporter did not explain the schema problem:\n${err}")
endif()

# 2. Explicit legacy export: file is tagged schema 1 and verified against LibTorch.
execute_process(COMMAND ${EXPORTER} --allow-legacy-schema ${CHECKPOINT} ${OUT}
    RESULT_VARIABLE rc OUTPUT_VARIABLE out ERROR_VARIABLE err)
message("${out}${err}")
if(NOT rc EQUAL 0)
    message(FATAL_ERROR "legacy export failed (${rc})")
endif()
file(SIZE "${OUT}" size)
if(NOT size EQUAL 102512)
    message(FATAL_ERROR "exported file is ${size} bytes, expected 102512")
endif()
file(READ "${OUT}" hdr LIMIT 52 HEX)
string(SUBSTRING "${hdr}" 96 8 schemaHex)
if(NOT schemaHex STREQUAL "01000000")
    message(FATAL_ERROR "legacy export must be tagged schema 1, header says '${schemaHex}'")
endif()

# 3. Deterministic.
execute_process(COMMAND ${EXPORTER} --allow-legacy-schema ${CHECKPOINT} ${dir}/legacy2.bin RESULT_VARIABLE rc2 OUTPUT_QUIET ERROR_QUIET)
if(NOT rc2 EQUAL 0)
    message(FATAL_ERROR "second export failed")
endif()
file(SHA256 "${OUT}" sha_a)
file(SHA256 "${dir}/legacy2.bin" sha_b)
if(NOT sha_a STREQUAL sha_b)
    message(FATAL_ERROR "exports differ between runs")
endif()

# 4. The game's AI player must refuse that model (schema mismatch), without a window.
execute_process(COMMAND ${PLAY} 2 --model ${OUT} --episodes 1 RESULT_VARIABLE rcp OUTPUT_QUIET ERROR_VARIABLE errp TIMEOUT 30)
if(rcp EQUAL 0 OR NOT errp MATCHES "incompatible state schema")
    message(FATAL_ERROR "play_hydronaut accepted/mishandled a schema-1 model:\n${errp}")
endif()

# 5. Never overwrites the checkpoint; missing checkpoint reported cleanly.
execute_process(COMMAND ${EXPORTER} --allow-legacy-schema ${CHECKPOINT} ${CHECKPOINT} RESULT_VARIABLE rc3 OUTPUT_QUIET ERROR_QUIET)
if(rc3 EQUAL 0)
    message(FATAL_ERROR "exporter accepted output == input checkpoint")
endif()
execute_process(COMMAND ${EXPORTER} ${dir}/no_such.pt ${dir}/never.bin RESULT_VARIABLE rc4 OUTPUT_QUIET ERROR_QUIET)
if(rc4 EQUAL 0 OR EXISTS "${dir}/never.bin")
    message(FATAL_ERROR "exporter mishandled a missing checkpoint")
endif()

file(SHA256 "${CHECKPOINT}" sha_after)
file(TIMESTAMP "${CHECKPOINT}" mtime_after "%s")
if(NOT sha_before STREQUAL sha_after OR NOT mtime_before STREQUAL mtime_after)
    message(FATAL_ERROR "checkpoint was modified!")
endif()
message("original checkpoint unchanged (sha256 ${sha_after}); legacy export tagged schema 1 and rejected by play")
