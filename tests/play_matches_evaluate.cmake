# play_hydronaut (the real window loop, here under xvfb) and evaluate_hydronaut (headless) must
# produce the SAME episode for the same seed, policy, action hold and episode limit: both build
# their Simulation from gameplayConfig(), so neither applies a rule the other does not.
# Inputs: PLAY, EVAL, LEVEL, WORKDIR (repo root, for assets/), OUT (scratch dir), XVFB (optional prefix list).
file(REMOVE_RECURSE "${OUT}")
file(MAKE_DIRECTORY "${OUT}")
foreach(policy heuristic random)
    execute_process(
        COMMAND ${XVFB} ${PLAY} ${LEVEL} 4242 --policy ${policy} --episodes 1 --max-frames 1500 --hold 4 8
        WORKING_DIRECTORY ${WORKDIR}
        RESULT_VARIABLE rc OUTPUT_VARIABLE pout ERROR_VARIABLE perr TIMEOUT 120)
    if(NOT rc EQUAL 0)
        message(FATAL_ERROR "play_hydronaut failed (rc=${rc})\n${pout}\n${perr}")
    endif()
    if(NOT pout MATCHES "Episode 1 \\| Frames: ([0-9]+) \\| Decisions: ([0-9]+) \\| Reward: ([-0-9.e+]+) \\| Treasures: ([0-9]+)")
        message(FATAL_ERROR "play_hydronaut episode summary missing:\n${pout}\n${perr}")
    endif()
    set(pFrames ${CMAKE_MATCH_1})
    set(pDec ${CMAKE_MATCH_2})
    set(pRew ${CMAKE_MATCH_3})
    set(pTres ${CMAKE_MATCH_4})
    execute_process(
        COMMAND ${EVAL} --policies ${policy} --levels ${LEVEL} --episodes 1 --seed 4242 --max-steps 1500 --hold 4 8 --csv-dir ${OUT}/${policy}
        WORKING_DIRECTORY ${WORKDIR}
        RESULT_VARIABLE rc2 OUTPUT_VARIABLE eout ERROR_VARIABLE eerr TIMEOUT 120)
    if(NOT rc2 EQUAL 0)
        message(FATAL_ERROR "evaluate_hydronaut failed (rc=${rc2})\n${eout}\n${eerr}")
    endif()
    file(STRINGS ${OUT}/${policy}/eval_episodes.csv rows)
    list(GET rows 1 row)
    string(REPLACE "," ";" f "${row}")
    # policy,level,episode,env_seed,reward,frames,survival_s,decisions,treasures,...
    list(GET f 4 eRew)
    list(GET f 5 eFrames)
    list(GET f 7 eDec)
    list(GET f 8 eTres)
    if(NOT pFrames STREQUAL eFrames OR NOT pDec STREQUAL eDec OR NOT pTres STREQUAL eTres OR NOT pRew STREQUAL eRew)
        message(FATAL_ERROR "level ${LEVEL} ${policy}: play_hydronaut (frames ${pFrames}, decisions ${pDec}, reward ${pRew}, treasures ${pTres}) "
                            "differs from evaluate_hydronaut (frames ${eFrames}, decisions ${eDec}, reward ${eRew}, treasures ${eTres})")
    endif()
    message("level ${LEVEL} ${policy}: play == evaluate (frames ${pFrames}, decisions ${pDec}, reward ${pRew}, treasures ${pTres})")
endforeach()
