"""Bounded retries for idempotent checkpoint copies, never game/API actions."""
import math
import re
import subprocess
import sys
import time


# Sharded saves are built here before atomic publication as state_<iteration>.
# Match both root-level and nested directories with gcloud's relative paths.
TEMPORARY_CHECKPOINT_EXCLUDE = r'(^|.*/)\.state_[0-9]+\.tmp-[^/]+(/.*)?$'


def _exclude_argument(pattern):
    """Encode one Python regex as one element of gcloud's ArgList flag.

    ``--exclude`` is list-valued: leading carets can introduce a custom
    delimiter, and commas otherwise split the regex (including ``{1,3}``).
    Choose an explicit delimiter absent from the pattern so neither regex
    anchors nor quantifiers are interpreted by the CLI's list parser.
    """
    delimiter = '__HUNL_RSYNC_EXCLUDE__'
    while delimiter in pattern:
        delimiter += '_'
    return '^' + delimiter + '^' + pattern


def exclude_temporary_checkpoint_uploads(command):
    """Add the temporary-state filter to local-to-GCS rsync commands.

    Repository callers place source/destination last. Keep existing exclusions,
    completed-state publication and cloud-to-local recovery downloads intact.
    Existing exclusions are Python regex strings, not encoded gcloud lists.
    """
    command = list(command)
    if (command[:3] != ['gcloud', 'storage', 'rsync'] or len(command) < 5
            or '://' in str(command[-2]) or not str(command[-1]).startswith('gs://')):
        return command
    for index in range(3, len(command) - 2):
        if command[index] in ('--exclude', '-x'):
            command[index + 1] = _exclude_argument(
                command[index + 1] + '|' + TEMPORARY_CHECKPOINT_EXCLUDE)
            return command
        if command[index].startswith('--exclude='):
            command[index] = '--exclude=' + _exclude_argument(
                command[index].split('=', 1)[1] + '|' + TEMPORARY_CHECKPOINT_EXCLUDE)
            return command
    command[3:3] = ['--exclude', _exclude_argument(TEMPORARY_CHECKPOINT_EXCLUDE)]
    return command


def transient_error(error):
    if isinstance(error, subprocess.TimeoutExpired):
        return True
    message = getattr(error, 'stderr', '') or ''
    if isinstance(message, bytes):
        message = message.decode('utf-8', errors='replace')
    # Match actual HTTP error/status lines, not incidental numbers in filenames.
    return bool(re.search(r'(?:HTTPError|HTTP(?:\s+Error)?|status(?:\s+code)?)\s*[:=]?\s*(?:408|429|500|502|503|504)\b',
                          message, re.IGNORECASE))


def run_transfer(command, *, timeout, attempts=4):
    """Retry cp/rsync of the same immutable data within one total time budget.

    Permission/configuration errors fail immediately. Publishers must still call
    this synchronously before moving pointers, policy markers or pruning state.
    """
    if command[:2] != ['gcloud', 'storage'] or command[2] not in ('cp', 'rsync'):
        raise ValueError('Retries are restricted to idempotent storage copies')
    if attempts < 1 or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError('Invalid transfer retry limits')
    command = exclude_temporary_checkpoint_uploads(command)
    deadline = time.monotonic() + timeout
    for attempt in range(attempts):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise subprocess.TimeoutExpired(command, timeout)
        try:
            result = subprocess.run(command, check=True, timeout=remaining,
                                    stderr=subprocess.PIPE, text=True)
            if result is not None and result.stderr:
                print(result.stderr, file=sys.stderr, end='')
            return result
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
            detail = getattr(error, 'stderr', None)
            if detail:
                if isinstance(detail, bytes):
                    detail = detail.decode('utf-8', errors='replace')
                print(detail, file=sys.stderr, end='')
            delay = (5, 15, 30)[min(attempt, 2)]
            if (attempt + 1 == attempts or not transient_error(error) or
                    deadline - time.monotonic() <= delay):
                raise
            print(f'Transient checkpoint transfer failure; retry {attempt+2}/{attempts} in {delay}s.', file=sys.stderr)
            time.sleep(delay)
