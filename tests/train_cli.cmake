# train_hydronaut end to end, with NO display server:
#   * runs headless and writes .pt (schema 3, the BEST validation checkpoint), .bin, *_final.*, training_log.csv,
#     validation_log.csv, diag_log.csv, replay_summary.csv
#   * the same seed reproduces the model byte-for-byte; another seed does not
#   * the exporter accepts the schema-3 checkpoint and agrees with the training-time .bin
#   * level-balanced replay: every logged training batch is 21/22 transitions from each level
#   * --baseline-589de8a trains the old 55-feature schema-2 network (uniform replay, per-episode epsilon)
#   * evaluate_hydronaut can load and run the trained model
#   * training refuses to write into the protected baseline names (original schema-1 checkpoint and
#     hydronaut_dqn_v2.*), which stay untouched
# Inputs: TRAIN, EXPORT, EVAL, WORKDIR (repo root, for assets/), OUT (scratch dir)
file(REMOVE_RECURSE "${OUT}")
file(MAKE_DIRECTORY "${OUT}")
set(ENV{DISPLAY} "")
set(ENV{WAYLAND_DISPLAY} "")
set(ENV{OMP_NUM_THREADS} "1")

function(run_train name seed)
    execute_process(
        COMMAND ${TRAIN} --episodes 8 --seed ${seed} --max-steps 400 --eval-every 4 --eval-episodes 2
                --log-dir ${OUT}/${name} --out ${OUT}/${name}/m.pt --quiet
        WORKING_DIRECTORY ${WORKDIR}
        RESULT_VARIABLE rc OUTPUT_VARIABLE out ERROR_VARIABLE err TIMEOUT 300)
    if(NOT rc EQUAL 0)
        message(FATAL_ERROR "train_hydronaut (${name}) failed without a display (rc=${rc})\n${out}\n${err}")
    endif()
endfunction()

run_train(a 5)
run_train(b 5)
run_train(c 6)
foreach(f m.bin)
    file(SHA256 ${OUT}/a/${f} sa)
    file(SHA256 ${OUT}/b/${f} sb)
    file(SHA256 ${OUT}/c/${f} sc)
    if(NOT sa STREQUAL sb)
        message(FATAL_ERROR "same seed produced different models: training is not reproducible")
    endif()
    if(sa STREQUAL sc)
        message(FATAL_ERROR "different seeds produced the same model")
    endif()
endforeach()
# validation log identical (no wall-clock columns)
foreach(f validation_log.csv diag_log.csv replay_summary.csv)
    file(READ ${OUT}/a/${f} fa)
    file(READ ${OUT}/b/${f} fb)
    if(NOT fa STREQUAL fb)
        message(FATAL_ERROR "${f} differs between identical runs")
    endif()
endforeach()
file(STRINGS ${OUT}/a/training_log.csv ta)
file(STRINGS ${OUT}/b/training_log.csv tb)
list(LENGTH ta nta)
if(NOT nta EQUAL 9)
    message(FATAL_ERROR "training_log.csv should have a header + 8 episodes, has ${nta} lines")
endif()
foreach(i RANGE 1 8)
    list(GET ta ${i} la)
    list(GET tb ${i} lb)
    # Every column is deterministic except the wall-clock `seconds` column (0-based index 23): drop it.
    string(REPLACE "," ";" la3 "${la}")
    string(REPLACE "," ";" lb3 "${lb}")
    list(REMOVE_AT la3 23)
    list(REMOVE_AT lb3 23)
    if(NOT la3 STREQUAL lb3)
        message(FATAL_ERROR "training_log row ${i} differs between identical runs:\n${la3}\n${lb3}")
    endif()
endforeach()

# validation really ran: 3 levels x 2 validations, a best checkpoint and a final model exist
file(STRINGS ${OUT}/a/validation_log.csv vl)
list(LENGTH vl nvl)
if(NOT nvl EQUAL 7)
    message(FATAL_ERROR "validation_log.csv should have a header + 6 rows, has ${nvl}")
endif()
foreach(f m.pt m.bin m_final.pt m_final.bin)
    if(NOT EXISTS ${OUT}/a/${f})
        message(FATAL_ERROR "missing ${f}")
    endif()
endforeach()
# the checkpoint carries schema 3; the exporter accepts it and reproduces the training-time model
execute_process(COMMAND ${EXPORT} ${OUT}/a/m.pt ${OUT}/a/exported.bin RESULT_VARIABLE rc OUTPUT_VARIABLE out ERROR_VARIABLE err)
if(NOT rc EQUAL 0)
    message(FATAL_ERROR "exporter rejected a schema-3 checkpoint\n${out}\n${err}")
endif()
file(SHA256 ${OUT}/a/m.bin s1)
file(SHA256 ${OUT}/a/exported.bin s2)
if(NOT s1 STREQUAL s2)
    message(FATAL_ERROR "exporter output differs from the .bin written by training")
endif()
# bytes 48..51 of the header are the state schema (little-endian uint32 == 3), the file has 56 inputs
file(READ ${OUT}/a/m.bin hdr LIMIT 52 HEX)
string(SUBSTRING "${hdr}" 96 8 schemaHex)
if(NOT schemaHex STREQUAL "03000000")
    message(FATAL_ERROR "state schema field is '${schemaHex}', expected 03000000")
endif()
file(SIZE ${OUT}/a/m.bin binSize)
if(NOT binSize EQUAL 103024)
    message(FATAL_ERROR "schema-3 model is ${binSize} bytes, expected 103024")
endif()

# the trained model is loadable by the evaluator (also with no display)
execute_process(COMMAND ${EVAL} --model ${OUT}/a/m.bin --policies dqn --levels 123 --episodes 2 --max-steps 300
    WORKING_DIRECTORY ${WORKDIR} RESULT_VARIABLE rc OUTPUT_VARIABLE out ERROR_VARIABLE err)
if(NOT rc EQUAL 0 OR NOT out MATCHES "dqn")
    message(FATAL_ERROR "evaluate_hydronaut could not use the trained model\n${out}\n${err}")
endif()

# level-balanced replay: every training batch is exactly 21/22 from each level once all levels are warm
execute_process(
    COMMAND ${TRAIN} --episodes 40 --seed 3 --schedule mixed --max-steps 400 --eval-every 0 --batch-log
            --log-dir ${OUT}/mixed --out ${OUT}/mixed/m.pt --quiet
    WORKING_DIRECTORY ${WORKDIR} RESULT_VARIABLE rc OUTPUT_QUIET ERROR_VARIABLE err TIMEOUT 300)
if(NOT rc EQUAL 0)
    message(FATAL_ERROR "mixed training run failed: ${err}")
endif()
file(STRINGS ${OUT}/mixed/batches.csv batches)
list(LENGTH batches nb)
if(nb LESS 200)
    message(FATAL_ERROR "expected many logged batches, got ${nb}")
endif()
list(REMOVE_AT batches 0)
set(tot1 0)
set(tot2 0)
set(tot3 0)
foreach(line IN LISTS batches)
    string(REPLACE "," ";" f "${line}")
    list(GET f 2 c1)
    list(GET f 3 c2)
    list(GET f 4 c3)
    math(EXPR sum "${c1} + ${c2} + ${c3}")
    if(NOT sum EQUAL 64)
        message(FATAL_ERROR "batch does not hold 64 samples: ${line}")
    endif()
    foreach(c ${c1} ${c2} ${c3})
        if(c LESS 21 OR c GREATER 22)
            message(FATAL_ERROR "level-balanced batch is not 21/22 per level: ${line}")
        endif()
    endforeach()
    math(EXPR tot1 "${tot1} + ${c1}")
    math(EXPR tot2 "${tot2} + ${c2}")
    math(EXPR tot3 "${tot3} + ${c3}")
endforeach()
math(EXPR d12 "${tot1} - ${tot2}")
math(EXPR d23 "${tot2} - ${tot3}")
if(d12 GREATER 1 OR d12 LESS -1 OR d23 GREATER 1 OR d23 LESS -1)
    message(FATAL_ERROR "levels were not sampled evenly overall: ${tot1} / ${tot2} / ${tot3}")
endif()
# no validation requested: the final model is the deliverable and is written to --out
if(NOT EXISTS ${OUT}/mixed/m.pt OR NOT EXISTS ${OUT}/mixed/m.bin)
    message(FATAL_ERROR "mixed run wrote no model")
endif()

# the old trainer, reproduced: 55-feature schema-2 network, shared uniform replay, per-episode epsilon
execute_process(
    COMMAND ${TRAIN} --baseline-589de8a --idle-timeout --schedule mixed --episodes 6 --seed 1 --max-steps 400 --eval-every 0
            --log-dir ${OUT}/legacy --out ${OUT}/legacy/m.pt --quiet
    WORKING_DIRECTORY ${WORKDIR} RESULT_VARIABLE rc OUTPUT_QUIET ERROR_VARIABLE err TIMEOUT 300)
if(NOT rc EQUAL 0)
    message(FATAL_ERROR "legacy-mode training failed: ${err}")
endif()
file(READ ${OUT}/legacy/m.bin hdr2 LIMIT 52 HEX)
string(SUBSTRING "${hdr2}" 96 8 schemaHex2)
file(SIZE ${OUT}/legacy/m.bin binSize2)
if(NOT schemaHex2 STREQUAL "02000000" OR NOT binSize2 EQUAL 102512)
    message(FATAL_ERROR "legacy mode must write a schema-2, 55-input model (got ${schemaHex2}, ${binSize2} bytes)")
endif()
# ... which the schema-3 loader of the evaluator refuses (never silently loaded as schema 3)
execute_process(COMMAND ${EVAL} --model ${OUT}/legacy/m.bin --policies dqn --levels 1 --episodes 1 --max-steps 100
    WORKING_DIRECTORY ${WORKDIR} RESULT_VARIABLE rc OUTPUT_VARIABLE out ERROR_VARIABLE err)
if(rc EQUAL 0 OR NOT err MATCHES "incompatible state schema")
    message(FATAL_ERROR "evaluate_hydronaut accepted a schema-2 model via --model:\n${out}\n${err}")
endif()
# ... and reads it only through the explicit baseline option
execute_process(COMMAND ${EVAL} --baseline-model ${OUT}/legacy/m.bin --policies baseline --levels 123 --episodes 2 --max-steps 200
    WORKING_DIRECTORY ${WORKDIR} RESULT_VARIABLE rc OUTPUT_VARIABLE out ERROR_VARIABLE err)
if(NOT rc EQUAL 0 OR NOT out MATCHES "dqn_v2")
    message(FATAL_ERROR "explicit --baseline-model failed:\n${out}\n${err}")
endif()

# training must refuse to write into the protected baseline models: the original (schema-1) checkpoint
# and the schema-2 model, by name and by schema; both files must stay byte-identical.
foreach(name hydronaut_dqn.pt hydronaut_dqn_v2.pt)
    set(prot "${WORKDIR}/${name}")
    set(copyDir "${OUT}/protected_by_name")
    file(MAKE_DIRECTORY "${copyDir}")
    # (a) by name, in a scratch directory: no file exists, the name alone is refused
    execute_process(COMMAND ${TRAIN} --episodes 1 --max-steps 50 --eval-every 0 --out ${copyDir}/${name}
        WORKING_DIRECTORY ${WORKDIR} RESULT_VARIABLE rc OUTPUT_QUIET ERROR_VARIABLE err)
    if(rc EQUAL 0 OR NOT err MATCHES "protected")
        message(FATAL_ERROR "training accepted the protected name ${name}: ${err}")
    endif()
    if(EXISTS ${copyDir}/${name})
        message(FATAL_ERROR "training created ${name}")
    endif()
    # (b) the real files in the repository root
    if(EXISTS "${prot}")
        file(SHA256 "${prot}" lb)
        execute_process(COMMAND ${TRAIN} --episodes 1 --max-steps 50 --eval-every 0 --out ${prot} --native-out ${OUT}/never.bin
            WORKING_DIRECTORY ${WORKDIR} RESULT_VARIABLE rc OUTPUT_QUIET ERROR_VARIABLE err)
        file(SHA256 "${prot}" la)
        if(rc EQUAL 0)
            message(FATAL_ERROR "training accepted ${name} as an output path")
        endif()
        if(NOT lb STREQUAL la)
            message(FATAL_ERROR "${name} was modified")
        endif()
    endif()
endforeach()
# a native output on a protected name is refused too
execute_process(COMMAND ${TRAIN} --episodes 1 --max-steps 50 --eval-every 0 --out ${OUT}/ok.pt --native-out ${OUT}/hydronaut_dqn_v2.bin
    WORKING_DIRECTORY ${WORKDIR} RESULT_VARIABLE rc OUTPUT_QUIET ERROR_VARIABLE err)
if(rc EQUAL 0 OR NOT err MATCHES "protected")
    message(FATAL_ERROR "training accepted a protected native output name: ${err}")
endif()
message("headless training reproducible; balanced batches; schema + protected-model protection OK")
