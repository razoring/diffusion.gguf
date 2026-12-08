add_executable(test_utf8
    unit/test_utf8.cpp
)
target_include_directories(test_utf8 PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../src)
target_link_libraries(test_utf8 PRIVATE diffusion_core)
add_test(NAME test_utf8 COMMAND test_utf8)

if (GGML_CUDA)
    add_executable(test_diff_device
        unit/test_diff_device.cu
    )
    set_source_files_properties(unit/test_diff_device.cu PROPERTIES LANGUAGE CUDA)
    target_include_directories(test_diff_device PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../src)
    target_link_libraries(test_diff_device PRIVATE diffusion_core)
    add_test(NAME test_diff_device COMMAND test_diff_device)

    add_executable(test_marlin_and_sharded_logits
        unit/test_marlin_and_sharded_logits.cu
    )
    set_source_files_properties(unit/test_marlin_and_sharded_logits.cu PROPERTIES LANGUAGE CUDA)
    target_include_directories(test_marlin_and_sharded_logits PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../src)
    target_link_libraries(test_marlin_and_sharded_logits PRIVATE diffusion_core)
    add_test(NAME test_marlin_and_sharded_logits COMMAND test_marlin_and_sharded_logits)

    add_executable(test_latency_breakdown
        unit/test_latency_breakdown.cu
    )
    set_source_files_properties(unit/test_latency_breakdown.cu PROPERTIES LANGUAGE CUDA)
    target_include_directories(test_latency_breakdown PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../src)
    target_link_libraries(test_latency_breakdown PRIVATE diffusion_core)

    add_executable(test_active_query_breakdown
        unit/test_active_query_breakdown.cu
    )
    set_source_files_properties(unit/test_active_query_breakdown.cu PROPERTIES LANGUAGE CUDA)
    target_include_directories(test_active_query_breakdown PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../src)
    target_link_libraries(test_active_query_breakdown PRIVATE diffusion_core)

    add_executable(test_sparse_graph_transitions
        unit/test_sparse_graph_transitions.cu
    )
    set_source_files_properties(unit/test_sparse_graph_transitions.cu PROPERTIES LANGUAGE CUDA)
    target_include_directories(test_sparse_graph_transitions PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../src)
    target_link_libraries(test_sparse_graph_transitions PRIVATE diffusion_core)

    add_executable(test_cuda13_graph_loop
        unit/test_cuda13_graph_loop.cu
    )
    set_source_files_properties(unit/test_cuda13_graph_loop.cu PROPERTIES LANGUAGE CUDA)
    target_include_directories(test_cuda13_graph_loop PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../src)
    target_link_libraries(test_cuda13_graph_loop PRIVATE diffusion_core)
    add_test(NAME test_cuda13_graph_loop COMMAND test_cuda13_graph_loop)
endif()

add_executable(test_diffusion_mock
    unit/test_diffusion_mock.cpp
)
target_include_directories(test_diffusion_mock PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../src)
target_link_libraries(test_diffusion_mock PRIVATE diffusion_core)
add_test(NAME test_diffusion_mock COMMAND test_diffusion_mock)

add_executable(test_pos_remapping
    unit/test_pos_remapping.cpp
)
target_include_directories(test_pos_remapping PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../src)
target_link_libraries(test_pos_remapping PRIVATE diffusion_core)
add_test(NAME test_pos_remapping COMMAND test_pos_remapping)

add_executable(test_system_tuner
    unit/test_system_tuner.cpp
)
target_include_directories(test_system_tuner PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../src)
target_link_libraries(test_system_tuner PRIVATE diffusion_core)
add_test(NAME test_system_tuner COMMAND test_system_tuner)

add_executable(test_cli_server_flags
    unit/test_cli_server_flags.cpp
)
target_include_directories(test_cli_server_flags PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../src)
target_link_libraries(test_cli_server_flags PRIVATE diffusion_core)
add_test(NAME test_cli_server_flags COMMAND test_cli_server_flags)

add_executable(test_mtmd_clip
    unit/test_mtmd_clip.cpp
)
target_include_directories(test_mtmd_clip PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../src)
target_link_libraries(test_mtmd_clip PRIVATE diffusion_core)
add_test(NAME test_mtmd_clip COMMAND test_mtmd_clip)

add_executable(test_chat_template
    unit/test_chat_template.cpp
)
target_include_directories(test_chat_template PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../src)
target_link_libraries(test_chat_template PRIVATE diffusion_core)
add_test(NAME test_chat_template COMMAND test_chat_template)

add_executable(test_qwen4exp_ops
    unit/test_qwen4exp_ops.cpp
)
target_include_directories(test_qwen4exp_ops PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../ggml/include)
target_link_libraries(test_qwen4exp_ops PRIVATE ggml ggml-base)
add_test(NAME test_qwen4exp_ops COMMAND test_qwen4exp_ops)

add_executable(test_deltalog_tiered
    unit/test_deltalog_tiered.cpp
)
target_include_directories(test_deltalog_tiered PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../ggml/include)
target_link_libraries(test_deltalog_tiered PRIVATE ggml ggml-base)
add_test(NAME test_deltalog_tiered COMMAND test_deltalog_tiered)

add_executable(test_phase_optimizations
    unit/test_phase_optimizations.cpp
)
target_include_directories(test_phase_optimizations PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../src)
target_link_libraries(test_phase_optimizations PRIVATE diffusion_core)
add_test(NAME test_phase_optimizations COMMAND test_phase_optimizations)
