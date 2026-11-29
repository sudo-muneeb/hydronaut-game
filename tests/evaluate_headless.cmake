# evaluate_hydronaut must run with NO display server at all, write its CSVs, and be
# bit-for-bit repeatable. Inputs: EVAL, WORKDIR (repo root, for assets/), OUT (scratch dir).
file(REMOVE_RECURSE "${OUT}")
file(MAKE_DIRECTORY "${OUT}")
set(ENV{DISPLAY} "")
set(ENV{WAYLAND_DISPLAY} "")
foreach(run a b)
    execute_process(
        COMMAND ${EVAL} --policies random,heuristic --episodes 4 --max-steps 900 --seed 5 --csv-dir ${OUT}/${run}
        WORKING_DIRECTORY ${WORKDIR}
        RESULT_VARIABLE rc OUTPUT_VARIABLE out ERROR_VARIABLE err TIMEOUT 120)
    if(NOT rc EQUAL 0)
        message(FATAL_ERROR "evaluate_hydronaut failed without a display (rc=${rc})\n${out}\n${err}")
    endif()
endforeach()
message("${out}")
foreach(f eval_summary.csv eval_episodes.csv)
    file(READ ${OUT}/a/${f} fa)
    file(READ ${OUT}/b/${f} fb)
    if(NOT fa STREQUAL fb)
        message(FATAL_ERROR "${f} differs between two identical runs: evaluation is not reproducible")
    endif()
endforeach()
file(STRINGS ${OUT}/a/eval_summary.csv lines)
list(LENGTH lines n)
if(NOT n EQUAL 7)   # header + 2 policies x 3 levels
    message(FATAL_ERROR "expected 7 CSV lines, got ${n}")
endif()
if(NOT out MATCHES "heuristic")
    message(FATAL_ERROR "heuristic missing from output")
endif()
message("headless evaluation OK and reproducible")
