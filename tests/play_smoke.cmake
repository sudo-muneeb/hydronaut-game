# Runs play_hydronaut for one episode on one level and checks it behaved.
# Inputs: PLAY, LEVEL, MODEL, WORKDIR, XVFB (optional "xvfb-run;-a" prefix list).
foreach(v PLAY LEVEL MODEL WORKDIR)
    if(NOT DEFINED ${v})
        message(FATAL_ERROR "play_smoke.cmake: ${v} not set")
    endif()
endforeach()
if(NOT EXISTS "${MODEL}")
    message(FATAL_ERROR "model not found: ${MODEL}")
endif()

execute_process(
    COMMAND ${XVFB} ${PLAY} ${LEVEL} 42 --model ${MODEL} --episodes 1 --max-frames 900 --hold 4 8
    WORKING_DIRECTORY ${WORKDIR}
    RESULT_VARIABLE rc OUTPUT_VARIABLE out ERROR_VARIABLE err
    TIMEOUT 100)
message("${out}")
if(NOT rc EQUAL 0)
    message(FATAL_ERROR "play_hydronaut level ${LEVEL} exited with '${rc}'\n${err}")
endif()
if(NOT out MATCHES "Native model loaded")
    message(FATAL_ERROR "model-loaded banner missing")
endif()
if(NOT out MATCHES "Episode 1 \\| Frames: ([0-9]+) \\| Decisions: ([0-9]+)")
    message(FATAL_ERROR "episode summary missing:\n${out}\n${err}")
endif()
if(CMAKE_MATCH_1 LESS 1 OR CMAKE_MATCH_2 LESS 1)
    message(FATAL_ERROR "episode ran zero frames/decisions")
endif()
if(err MATCHES "FATAL|invalid action")
    message(FATAL_ERROR "unexpected error output:\n${err}")
endif()
message("level ${LEVEL}: frames=${CMAKE_MATCH_1} decisions=${CMAKE_MATCH_2} OK")
