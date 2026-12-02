/******************************************************************************
 *
 *  @file src/runtime/slurm.h
 *  @brief Slurm environment check, remaining time, and overtime queries.
 *
 *  @project general_cpp
 *  @author  Maksymilian Kliczkowski
 *
 *  @copyright   (c) 2024-2026 Maksymilian Kliczkowski
 *  SPDX-License-Identifier: MIT
 *
 ******************************************************************************/

#pragma once

#include <csignal>
#include <string>

namespace Slurm
{
    /**
     * @brief Checks if the current environment is a SLURM job.
     * @return true inside a SLURM job.
     */
    [[nodiscard]] bool is_slurm();

    /**
     * @brief Get the remaining time for the current SLURM job.
     * @details Executes `scontrol show job $SLURM_JOB_ID`.
     * @return Remaining seconds, or -1.
     */
    [[nodiscard]] int get_remaining_time();

    /**
     * @brief Checks if the remaining time is less than the specified threshold.
     * @details Queries scontrol.
     * @param limit_seconds Threshold in seconds.
     */
    [[nodiscard]] bool is_overtime(int limit_seconds = 1000);

    /**
     * @brief Checks if the remaining time is less than the limit, using a local stopwatch fallback or SLURM.
     * @details If start_time_seconds >= 0 and job_time_seconds >= 0, uses local clock elapsed time.
     *          Otherwise falls back to SLURM.
     * @param limit_seconds Threshold in seconds.
     * @param start_time_seconds Start of the job on the local clock, in seconds.
     * @param job_time_seconds Length of the job, in seconds.
     * @param verbose Log the remaining time.
     */
    [[nodiscard]] bool is_overtime(int limit_seconds, double start_time_seconds, double job_time_seconds, bool verbose = false);

    /**
     * @brief Checks if the remaining time is less than the limit, caching the SLURM scontrol query for a given interval.
     * @param limit_seconds Threshold in seconds.
     * @param poll_interval_seconds Time between two scontrol queries, in seconds.
     */
    [[nodiscard]] bool is_overtime_cached(int limit_seconds, int poll_interval_seconds = 30);

    /** Install async-signal-safe stop notification for scheduler pre-timeout signals. */
    void install_checkpoint_signal_handlers();
    /** True after SIGUSR1, SIGTERM, or SIGINT. Safe to poll between work units. */
    [[nodiscard]] bool checkpoint_requested() noexcept;
    /** Signal that requested the stop, or zero. */
    [[nodiscard]] int checkpoint_signal() noexcept;
    /** Clear a handled request after the application has saved durable state. */
    void clear_checkpoint_request() noexcept;
    /** Recommended sbatch directive value, e.g. "B:USR1@120". */
    [[nodiscard]] std::string checkpoint_signal_spec(int lead_seconds = 120);
}

// -----------------------------------------------------------------------------
//! EOF
// -----------------------------------------------------------------------------
