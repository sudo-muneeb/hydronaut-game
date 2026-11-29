cmake_minimum_required(VERSION 3.18)
project(Hydronaut LANGUAGES CXX)

# ─── C++ Standard ─────────────────────────────────────────────────────────────
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)   # -std=c++17 (not gnu++17): also keeps FP contraction off,
                                # which makes NativeDQN results bit-for-bit repeatable.
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# ─── Build flavours ───────────────────────────────────────────────────────────
#  HYDRONAUT_WITH_TORCH=OFF (default)  "game build"
#      SFML + native C++ inference only. find_package(Torch) is never called and
#      nothing links LibTorch. Builds the game, AI playback, headless evaluation,
#      benchmarks and every test that does not need LibTorch.
#  HYDRONAUT_WITH_TORCH=ON             "development build"
#      Adds LibTorch training/export: train_hydronaut, export_hydronaut_model,
#      eval_native_vs_torch, the DQN-maths/parity tests, and the real
#      "Train on My Play" backend inside `hydronaut`.
option(HYDRONAUT_WITH_TORCH "Build LibTorch training, model export and parity tools" OFF)

# ─── SFML ─────────────────────────────────────────────────────────────────────
find_package(SFML 2.5 COMPONENTS graphics window system audio REQUIRED)

# ─── LibTorch (optional) ──────────────────────────────────────────────────────
#   cmake -B build-train -DHYDRONAUT_WITH_TORCH=ON -DCMAKE_PREFIX_PATH=$PWD/libtorch
if(HYDRONAUT_WITH_TORCH)
    find_package(Torch REQUIRED)
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${TORCH_CXX_FLAGS}")
endif()

set(HYDRONAUT_WARN -Wall -Wextra)

# ─── Native inference library (standard C++ only) ─────────────────────────────
add_library(hydronaut_native STATIC src/NativeDQN.cpp)
target_include_directories(hydronaut_native PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_options(hydronaut_native PRIVATE ${HYDRONAUT_WARN} -O2)

# ─── Simulation core (standard C++ only: no SFML, no window, no clock, no I/O) ─
add_library(hydronaut_sim STATIC
    src/EntityState.cpp
    src/Submarine.cpp
    src/Obstacles.cpp
    src/RewardStrategy.cpp
    src/Simulation.cpp
    src/Policies.cpp
    src/Episode.cpp
)
target_include_directories(hydronaut_sim PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(hydronaut_sim PUBLIC hydronaut_native)
target_compile_options(hydronaut_sim PRIVATE ${HYDRONAUT_WARN} -O2)

# ─── Collision-mask loader: sf::Image as a PNG decoder ONLY ───────────────────
# Links sfml-graphics/system but never creates a window, GL context or texture,
# so everything built on it runs without a display server.
add_library(hydronaut_masks STATIC src/MaskLoader.cpp)
target_link_libraries(hydronaut_masks PUBLIC hydronaut_sim sfml-graphics sfml-system)
target_compile_options(hydronaut_masks PRIVATE ${HYDRONAUT_WARN} -O2 -Wno-deprecated-declarations)

# ─── Command pattern (human input -> actions); optional telemetry file, off by default ──
add_library(hydronaut_commands STATIC src/CommandQueue.cpp)
target_include_directories(hydronaut_commands PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_options(hydronaut_commands PRIVATE ${HYDRONAUT_WARN} -O2)

# ─── Game library (window, rendering, input, menu) ────────────────────────────
add_library(hydronaut_lib STATIC
    src/AssetManager.cpp
    src/Particle.cpp
    src/GameView.cpp
    src/GameSession.cpp
    src/Menu.cpp
)
target_link_libraries(hydronaut_lib PUBLIC
    hydronaut_commands hydronaut_masks hydronaut_sim hydronaut_native
    sfml-graphics sfml-window sfml-system sfml-audio)
target_compile_options(hydronaut_lib PRIVATE ${HYDRONAUT_WARN} -O2 -Wno-deprecated-declarations)

# ─── "Train on My Play" backends (pick exactly one per executable) ────────────
# GameSession calls HumanTrainer, so every executable that links hydronaut_lib needs a
# definition. The stub is inert; the Torch one trains from human play.
# NOTE: list hydronaut_lib BEFORE the backend (static-library link order).
add_library(hydronaut_trainer_stub STATIC src/HumanTrainerStub.cpp)
target_link_libraries(hydronaut_trainer_stub PUBLIC hydronaut_native)
target_compile_options(hydronaut_trainer_stub PRIVATE ${HYDRONAUT_WARN} -O2)

if(HYDRONAUT_WITH_TORCH)
    add_library(hydronaut_trainer_torch STATIC src/HumanTrainer.cpp)
    target_include_directories(hydronaut_trainer_torch PRIVATE ${TORCH_INCLUDE_DIRS})
    target_link_libraries(hydronaut_trainer_torch PUBLIC hydronaut_sim hydronaut_native ${TORCH_LIBRARIES})
    target_compile_options(hydronaut_trainer_torch PRIVATE ${HYDRONAUT_WARN} -O2 -Wno-deprecated-declarations)
    set(HYDRONAUT_GAME_TRAINER hydronaut_trainer_torch)
else()
    set(HYDRONAUT_GAME_TRAINER hydronaut_trainer_stub)
endif()

# ─── Executables that never need LibTorch ─────────────────────────────────────
add_executable(hydronaut src/main.cpp)
target_link_libraries(hydronaut PRIVATE hydronaut_lib ${HYDRONAUT_GAME_TRAINER})

add_executable(play_hydronaut src/play.cpp)
target_link_libraries(play_hydronaut PRIVATE hydronaut_lib hydronaut_trainer_stub)

# Headless evaluation of frozen policies (random / heuristic / native DQN).
add_executable(evaluate_hydronaut src/evaluate.cpp)
target_link_libraries(evaluate_hydronaut PRIVATE hydronaut_masks)

# Benchmarks (the learn() benchmark is compiled only in the Torch build).
add_executable(bench_hydronaut src/bench.cpp)
target_link_libraries(bench_hydronaut PRIVATE hydronaut_masks)

# ─── LibTorch-only executables ────────────────────────────────────────────────
if(HYDRONAUT_WITH_TORCH)
    target_compile_definitions(bench_hydronaut PRIVATE HYDRONAUT_WITH_TORCH)
    target_include_directories(bench_hydronaut PRIVATE ${TORCH_INCLUDE_DIRS})
    target_link_libraries(bench_hydronaut PRIVATE ${TORCH_LIBRARIES})

    # Headless training (no window, no display): writes .pt and .bin
    add_executable(train_hydronaut src/train.cpp)
    target_include_directories(train_hydronaut PRIVATE ${TORCH_INCLUDE_DIRS})
    target_link_libraries(train_hydronaut PRIVATE hydronaut_masks ${TORCH_LIBRARIES})

    # .pt -> .bin converter (read-only on the .pt; rejects incompatible state schemas)
    add_executable(export_hydronaut_model src/export_dqn.cpp)
    target_include_directories(export_hydronaut_model PRIVATE ${TORCH_INCLUDE_DIRS})
    target_link_libraries(export_hydronaut_model PRIVATE hydronaut_native ${TORCH_LIBRARIES})

    # Drive the real simulation with native and LibTorch policies and compare
    add_executable(eval_native_vs_torch src/eval_native_vs_torch.cpp)
    target_include_directories(eval_native_vs_torch PRIVATE ${TORCH_INCLUDE_DIRS})
    target_link_libraries(eval_native_vs_torch PRIVATE hydronaut_masks ${TORCH_LIBRARIES})

    set(HYDRONAUT_TORCH_TARGETS hydronaut train_hydronaut export_hydronaut_model eval_native_vs_torch
                                bench_hydronaut)
endif()

# ─── Tests ────────────────────────────────────────────────────────────────────
include(CTest)
if(BUILD_TESTING)
    set(HYDRONAUT_WORK "${CMAKE_CURRENT_BINARY_DIR}/test_work")
    file(MAKE_DIRECTORY "${HYDRONAUT_WORK}")

    # Run window-creating tests under a virtual display when none is available.
    find_program(HYDRONAUT_XVFB_RUN xvfb-run)
    set(HYDRONAUT_DISPLAY_WRAPPER "")
    if(HYDRONAUT_XVFB_RUN AND NOT DEFINED ENV{DISPLAY})
        set(HYDRONAUT_DISPLAY_WRAPPER ${HYDRONAUT_XVFB_RUN} -a)
    endif()

    # --- unit tests: standard C++ only -------------------------------------------------------
    add_executable(test_native_dqn tests/test_native_dqn.cpp)
    target_link_libraries(test_native_dqn PRIVATE hydronaut_native)
    add_test(NAME NativeDQN COMMAND test_native_dqn)

    add_executable(test_rl_core tests/test_rl_core.cpp)
    target_link_libraries(test_rl_core PRIVATE hydronaut_sim)
    add_test(NAME RlCore COMMAND test_rl_core)

    add_executable(test_simulation_logic tests/test_simulation_logic.cpp)
    target_link_libraries(test_simulation_logic PRIVATE hydronaut_sim)
    add_test(NAME SimulationLogic COMMAND test_simulation_logic)

    # --- tests on the real sprites (PNG decode only; no display) -----------------------------
    add_executable(test_simulation tests/test_simulation.cpp)
    target_link_libraries(test_simulation PRIVATE hydronaut_masks)
    add_test(NAME Simulation COMMAND test_simulation WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})

    add_executable(test_execution_paths tests/test_execution_paths.cpp)
    target_link_libraries(test_execution_paths PRIVATE hydronaut_masks)
    add_test(NAME ExecutionPathsEquivalent COMMAND test_execution_paths WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})

    add_executable(test_collision_parity tests/test_collision_parity.cpp)
    target_link_libraries(test_collision_parity PRIVATE hydronaut_masks)
    add_test(NAME CollisionParityWithSFML COMMAND test_collision_parity WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})

    # Headless proof: the evaluation CLI must run with no display server at all.
    add_test(NAME EvaluateHeadlessNoDisplay
        COMMAND ${CMAKE_COMMAND}
            -DEVAL=$<TARGET_FILE:evaluate_hydronaut> -DWORKDIR=${CMAKE_CURRENT_SOURCE_DIR}
            -DOUT=${HYDRONAUT_WORK}/eval_headless
            -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/evaluate_headless.cmake)

    # Independent cross-check of the documented binary format + engine in numpy.
    add_executable(native_infer_cli tests/native_infer_cli.cpp)
    target_link_libraries(native_infer_cli PRIVATE hydronaut_native)

    # Seeded random SCHEMA-3 model for tests that need *a* model (not a trained one).
    add_executable(make_test_model tests/make_test_model.cpp)
    target_link_libraries(make_test_model PRIVATE hydronaut_native)
    add_test(NAME MakeTestModel COMMAND make_test_model ${HYDRONAUT_WORK}/test_model.bin)
    set_tests_properties(MakeTestModel PROPERTIES FIXTURES_SETUP hydronaut_test_model)

    find_package(Python3 COMPONENTS Interpreter)
    if(Python3_FOUND)
        execute_process(COMMAND ${Python3_EXECUTABLE} -c "import numpy"
                        RESULT_VARIABLE _np_rc OUTPUT_QUIET ERROR_QUIET)
        if(_np_rc EQUAL 0)
            add_test(NAME FormatSpecPython
                COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/verify_format.py
                        ${HYDRONAUT_WORK}/test_model.bin $<TARGET_FILE:native_infer_cli>)
            set_tests_properties(FormatSpecPython PROPERTIES FIXTURES_REQUIRED hydronaut_test_model)
        endif()
    endif()

    # --- play_hydronaut ----------------------------------------------------------------------
    # error handling (no window needed: the model is loaded before any window opens)
    foreach(mode missing corrupt legacy schema2)
        add_test(NAME PlayModel_${mode}
            COMMAND ${CMAKE_COMMAND}
                -DPLAY=$<TARGET_FILE:play_hydronaut> -DMODE=${mode}
                -DWORK=${HYDRONAUT_WORK}
                -DLEGACY=${CMAKE_CURRENT_SOURCE_DIR}/hydronaut_dqn.bin
                -DLEGACY2=${CMAKE_CURRENT_SOURCE_DIR}/hydronaut_dqn_v2.bin
                -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/play_model_errors.cmake)
    endforeach()
    # The real play_hydronaut window loop and the headless evaluator must report the very same
    # episode (frames, decisions, reward, treasures) for the same seed and policy: they share the rules.
    foreach(lvl 1 2 3)
        add_test(NAME PlayMatchesEvaluate${lvl}
            COMMAND ${CMAKE_COMMAND}
                -DPLAY=$<TARGET_FILE:play_hydronaut> -DEVAL=$<TARGET_FILE:evaluate_hydronaut> -DLEVEL=${lvl}
                "-DXVFB=${HYDRONAUT_DISPLAY_WRAPPER}"
                -DWORKDIR=${CMAKE_CURRENT_SOURCE_DIR} -DOUT=${HYDRONAUT_WORK}/play_vs_eval${lvl}
                -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/play_matches_evaluate.cmake)
        set_tests_properties(PlayMatchesEvaluate${lvl} PROPERTIES TIMEOUT 180)
    endforeach()

    # smoke test on each level with a schema-3 model (windowed; xvfb when no DISPLAY)
    foreach(lvl 1 2 3)
        add_test(NAME PlayLevel${lvl}
            COMMAND ${CMAKE_COMMAND}
                -DPLAY=$<TARGET_FILE:play_hydronaut> -DLEVEL=${lvl}
                -DMODEL=${HYDRONAUT_WORK}/test_model.bin
                "-DXVFB=${HYDRONAUT_DISPLAY_WRAPPER}"
                -DWORKDIR=${CMAKE_CURRENT_SOURCE_DIR}
                -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/play_smoke.cmake)
        set_tests_properties(PlayLevel${lvl} PROPERTIES TIMEOUT 120 FIXTURES_REQUIRED hydronaut_test_model)
    endforeach()

    # --- LibTorch tests ----------------------------------------------------------------------
    if(HYDRONAUT_WITH_TORCH)
        # DQN mathematics (semi-MDP target, terminal vs truncation), seeding, checkpoint schema
        add_executable(test_dqn_math tests/test_dqn_math.cpp)
        target_include_directories(test_dqn_math PRIVATE ${TORCH_INCLUDE_DIRS})
        target_link_libraries(test_dqn_math PRIVATE hydronaut_masks ${TORCH_LIBRARIES})
        list(APPEND HYDRONAUT_TORCH_TARGETS test_dqn_math)
        file(MAKE_DIRECTORY "${HYDRONAUT_WORK}/dqn_math")
        add_test(NAME DqnMath COMMAND test_dqn_math WORKING_DIRECTORY ${HYDRONAUT_WORK}/dqn_math)
        set_tests_properties(DqnMath PROPERTIES TIMEOUT 300)

        # Exporter + numerical parity of the native engine against LibTorch
        add_executable(test_native_parity tests/test_native_parity.cpp)
        target_include_directories(test_native_parity PRIVATE ${TORCH_INCLUDE_DIRS})
        target_compile_definitions(test_native_parity PRIVATE HYDRONAUT_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
        target_link_libraries(test_native_parity PRIVATE hydronaut_masks ${TORCH_LIBRARIES})
        list(APPEND HYDRONAUT_TORCH_TARGETS test_native_parity)
        # Original (schema-1) checkpoint if present (parity of the inference engine is schema-independent)
        if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/hydronaut_dqn.pt")
            add_test(NAME NativeParityOriginalCheckpoint
                COMMAND test_native_parity --checkpoint ${CMAKE_CURRENT_SOURCE_DIR}/hydronaut_dqn.pt --allow-legacy-schema
                WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
            set_tests_properties(NativeParityOriginalCheckpoint PROPERTIES TIMEOUT 900)
        endif()
        # SYNTHETIC seeded network, strict 1e-5 absolute: proves the engine meets the tolerance
        # wherever float32 resolution allows. Not a trained-model test.
        add_test(NAME NativeParitySynthetic
            COMMAND test_native_parity --synthetic --strict
            WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
        set_tests_properties(NativeParitySynthetic PROPERTIES TIMEOUT 900)

        # "Train on My Play" backend: trains, saves .pt, exports .bin (scratch dir only).
        add_executable(test_human_trainer tests/test_human_trainer.cpp)
        target_include_directories(test_human_trainer PRIVATE ${TORCH_INCLUDE_DIRS})
        target_link_libraries(test_human_trainer PRIVATE hydronaut_trainer_torch)
        list(APPEND HYDRONAUT_TORCH_TARGETS test_human_trainer)
        file(MAKE_DIRECTORY "${HYDRONAUT_WORK}/human")
        add_test(NAME HumanTrainerTorch COMMAND test_human_trainer WORKING_DIRECTORY ${HYDRONAUT_WORK}/human)
        set_tests_properties(HumanTrainerTorch PROPERTIES TIMEOUT 300)

        # Training CLI: no DISPLAY at all, seeded reproducibility, checkpoint + schema protection
        add_test(NAME TrainHeadlessReproducible
            COMMAND ${CMAKE_COMMAND}
                -DTRAIN=$<TARGET_FILE:train_hydronaut> -DEXPORT=$<TARGET_FILE:export_hydronaut_model>
                -DEVAL=$<TARGET_FILE:evaluate_hydronaut> -DWORKDIR=${CMAKE_CURRENT_SOURCE_DIR}
                -DOUT=${HYDRONAUT_WORK}/train_cli
                -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/train_cli.cmake)
        set_tests_properties(TrainHeadlessReproducible PROPERTIES TIMEOUT 600)

        # The original checkpoint: the exporter must reject it by default and export it only
        # with --allow-legacy-schema; the checkpoint file must be byte-identical afterwards.
        if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/hydronaut_dqn.pt")
            add_test(NAME ExportLegacyCheckpoint
                COMMAND ${CMAKE_COMMAND}
                    -DEXPORTER=$<TARGET_FILE:export_hydronaut_model>
                    -DPLAY=$<TARGET_FILE:play_hydronaut>
                    -DCHECKPOINT=${CMAKE_CURRENT_SOURCE_DIR}/hydronaut_dqn.pt
                    -DOUT=${HYDRONAUT_WORK}/legacy_export/legacy.bin
                    -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/export_checkpoint.cmake)
            set_tests_properties(ExportLegacyCheckpoint PROPERTIES TIMEOUT 120)
        else()
            message(STATUS "hydronaut_dqn.pt not found: legacy checkpoint tests not registered")
        endif()
    endif()
endif()

if(HYDRONAUT_WITH_TORCH)
    foreach(tgt ${HYDRONAUT_TORCH_TARGETS})
        set_target_properties(${tgt} PROPERTIES
            BUILD_RPATH   "${TORCH_INSTALL_PREFIX}/lib"
            INSTALL_RPATH "${TORCH_INSTALL_PREFIX}/lib")
    endforeach()
endif()

# ─── Install (used by scripts/package-linux.sh) ───────────────────────────────
install(TARGETS hydronaut play_hydronaut evaluate_hydronaut RUNTIME DESTINATION bin)
install(DIRECTORY assets DESTINATION .)

# ─── Summary ──────────────────────────────────────────────────────────────────
message(STATUS "")
message(STATUS "────────────────────────────────────────────────")
message(STATUS "  Hydronaut build configuration")
message(STATUS "  HYDRONAUT_WITH_TORCH : ${HYDRONAUT_WITH_TORCH}")
if(HYDRONAUT_WITH_TORCH)
    message(STATUS "  Torch root           : ${TORCH_INSTALL_PREFIX}")
    message(STATUS "  Targets              : hydronaut | play_hydronaut | evaluate_hydronaut | bench_hydronaut |")
    message(STATUS "                         train_hydronaut | export_hydronaut_model | eval_native_vs_torch")
else()
    message(STATUS "  Torch                : not used (no find_package(Torch))")
    message(STATUS "  Targets              : hydronaut | play_hydronaut | evaluate_hydronaut | bench_hydronaut")
    message(STATUS "  Training/export      : unavailable (configure with -DHYDRONAUT_WITH_TORCH=ON)")
endif()
message(STATUS "────────────────────────────────────────────────")
message(STATUS "")
