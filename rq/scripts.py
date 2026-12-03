import calendar
import logging
from typing import Any, Literal

from .defaults import RQ_KEY_PREFIX
from .exceptions import DuplicateJobError
from .logutils import blue, green

logger = logging.getLogger('rq.scripts')

# Lua script for atomic unique enqueue: check existence, save job, push to queue
UNIQUE_ENQUEUE_SCRIPT = """
    -- KEYS[1] = job key (rq:job:{job_id})
    -- KEYS[2] = queue key (rq:queue:{queue_name})
    -- ARGV[1] = job_id
    -- ARGV[2] = push direction ("L", "R", or "N" for no push)
    -- ARGV[3] = TTL in seconds (-1 for no TTL)
    -- ARGV[4+] = field1, value1, field2, value2, ... for HSET

    -- Check if job hash already exists
    if redis.call("EXISTS", KEYS[1]) == 1 then
        return 0  -- Duplicate, reject
    end

    -- Save job hash
    if #ARGV > 3 then
        redis.call("HSET", KEYS[1], unpack(ARGV, 4))
    end

    -- Set TTL if specified
    local ttl = tonumber(ARGV[3])
    if ttl and ttl > 0 then
        redis.call("EXPIRE", KEYS[1], ttl)
    end

    -- Push job ID to queue (skip if "N")
    if ARGV[2] == "L" then
        redis.call("LPUSH", KEYS[2], ARGV[1])
    elseif ARGV[2] == "R" then
        redis.call("RPUSH", KEYS[2], ARGV[1])
    end

    return 1  -- Success
"""

# Cache registered scripts per connection
_registered_scripts: dict[Any, Any] = {}


def get_unique_enqueue_script(connection):
    """Get or create the registered Lua script for unique enqueue."""
    if connection not in _registered_scripts:
        _registered_scripts[connection] = connection.register_script(UNIQUE_ENQUEUE_SCRIPT)
    return _registered_scripts[connection]


def save_unique_job(connection, queue_key, job, enqueue=True, at_front=False):
    """Atomically check uniqueness, save job, and optionally push to queue using Lua script.

    Args:
        connection: Redis connection
        queue_key (str): The Redis key for the queue
        job (Job): The job to enqueue
        enqueue (bool): Whether to push job ID to the queue. Defaults to True.
            Set to False for sync jobs that don't need to be queued.
        at_front (bool): Whether to push to front of queue

    Returns:
        bool: True if job was enqueued, False if duplicate exists

    Raises:
        DuplicateJobError: If a job with the same ID already exists
    """
    script = get_unique_enqueue_script(connection)

    hset_args = _build_hset_args(job)

    # Determine TTL (-1 means no TTL)
    ttl = job.ttl if job.ttl is not None else -1

    # Determine push direction: "L" for front, "R" for back, "N" for no push
    if not enqueue:
        push_direction = 'N'
    elif at_front:
        push_direction = 'L'
    else:
        push_direction = 'R'

    # Execute the Lua script
    result = script(
        keys=[job.key, queue_key],
        args=[job.id, push_direction, ttl] + hset_args,
    )

    if result == 0:
        raise DuplicateJobError(f"Job with ID '{job.id}' already exists")

    logger.debug('Uniquely enqueued job %s into %s', blue(job.id), green(queue_key))
    return True


# Lua script for atomic unique schedule: check existence, save job, add to scheduled registry
UNIQUE_SCHEDULE_SCRIPT = """
    -- KEYS[1] = job key (rq:job:{job_id})
    -- KEYS[2] = scheduled registry key (rq:scheduled:{queue_name})
    -- KEYS[3] = queues key (rq:queues)
    -- ARGV[1] = job_id
    -- ARGV[2] = TTL in seconds (-1 for no TTL)
    -- ARGV[3] = scheduled timestamp (UTC)
    -- ARGV[4] = queue key (rq:queue:{queue_name})
    -- ARGV[5+] = field1, value1, field2, value2, ... for HSET

    -- Check if job hash already exists
    if redis.call("EXISTS", KEYS[1]) == 1 then
        return 0  -- Duplicate, reject
    end

    -- Save job hash
    if #ARGV > 4 then
        redis.call("HSET", KEYS[1], unpack(ARGV, 5))
    end

    -- Set TTL if specified
    local ttl = tonumber(ARGV[2])
    if ttl and ttl > 0 then
        redis.call("EXPIRE", KEYS[1], ttl)
    end

    -- Add to scheduled registry sorted set
    redis.call("ZADD", KEYS[2], tonumber(ARGV[3]), ARGV[1])

    -- Register queue
    redis.call("SADD", KEYS[3], ARGV[4])

    return 1  -- Success
"""


def _build_hset_args(job):
    """Build flat list of field/value pairs from job.to_dict() for use in Lua HSET calls."""
    job_data = job.to_dict()
    hset_args = []
    for key, value in job_data.items():
        if value is not None:
            hset_args.append(key)
            if isinstance(value, bytes):
                hset_args.append(value)
            else:
                hset_args.append(str(value) if not isinstance(value, str) else value)
    return hset_args


_registered_schedule_scripts: dict[Any, Any] = {}


def get_unique_schedule_script(connection):
    """Get or create the registered Lua script for unique schedule."""
    if connection not in _registered_schedule_scripts:
        _registered_schedule_scripts[connection] = connection.register_script(UNIQUE_SCHEDULE_SCRIPT)
    return _registered_schedule_scripts[connection]


def schedule_unique_job(connection, queue_key, registry_key, job, scheduled_datetime):
    """Atomically check uniqueness, save job, and add to scheduled registry using Lua script.

    Args:
        connection: Redis connection
        queue_key (str): The Redis key for the queue (e.g. rq:queue:default)
        registry_key (str): The Redis key for the scheduled registry (e.g. rq:scheduled:default)
        job (Job): The job to schedule
        scheduled_datetime (datetime): The scheduled execution time

    Returns:
        bool: True if job was scheduled successfully

    Raises:
        DuplicateJobError: If a job with the same ID already exists
    """
    script = get_unique_schedule_script(connection)

    hset_args = _build_hset_args(job)

    # Determine TTL (-1 means no TTL)
    ttl = job.ttl if job.ttl is not None else -1

    # Convert datetime to UTC timestamp (same logic as ScheduledJobRegistry.schedule)
    if not scheduled_datetime.tzinfo:
        scheduled_datetime = scheduled_datetime.astimezone()
    timestamp = calendar.timegm(scheduled_datetime.utctimetuple())

    queues_key = RQ_KEY_PREFIX + ':queues'

    result = script(
        keys=[job.key, registry_key, queues_key],
        args=[job.id, ttl, timestamp, queue_key] + hset_args,
    )

    if result == 0:
        raise DuplicateJobError(f"Job with ID '{job.id}' already exists")

    logger.debug('Uniquely scheduled job %s in %s', blue(job.id), green(registry_key))
    return True


# Lua script for atomic lock acquire-or-refresh.
ACQUIRE_OR_REFRESH_LOCK_SCRIPT = """
    -- KEYS[1] = lock key
    -- ARGV[1] = owner token
    -- ARGV[2] = TTL in seconds
    -- returns 1 = acquired, 2 = refreshed, 0 = taken by another owner
    local value = redis.call('GET', KEYS[1])
    if not value then
        redis.call('SET', KEYS[1], ARGV[1], 'EX', ARGV[2])
        return 1
    elseif value == ARGV[1] then
        redis.call('EXPIRE', KEYS[1], ARGV[2])
        return 2
    end
    return 0
"""


def acquire_or_refresh_lock(
    connection, lock_key: str, owner_token: str, ttl: int
) -> Literal['acquired', 'refreshed', 'taken']:
    """Atomically acquire a lock or refresh its TTL if already held by `owner_token`.

    Args:
        connection: Redis connection
        lock_key (str): The Redis key for the lock
        owner_token (str): Token identifying the lock owner
        ttl (int): Lock TTL in seconds

    Returns:
        str: `acquired` if the lock was empty and is now owned, `refreshed` if it
            already held `owner_token` and its TTL was extended, `taken` if it is
            held by another owner (left untouched).
    """
    script = connection.register_script(ACQUIRE_OR_REFRESH_LOCK_SCRIPT)
    result = script(keys=[lock_key], args=[owner_token, ttl])
    if result == 1:
        return 'acquired'
    elif result == 2:
        return 'refreshed'
    return 'taken'


# Lua script for atomic token-checked lock release. A plain GET + DEL sequence is racy:
# the lock can change owners between the two commands, deleting another owner's lock.
RELEASE_LOCK_SCRIPT = """
    -- KEYS[1] = lock key
    -- ARGV[1] = owner token
    -- returns 1 = deleted, 0 = not owned (absent or taken by another owner, left untouched)
    if redis.call('GET', KEYS[1]) == ARGV[1] then
        return redis.call('DEL', KEYS[1])
    end
    return 0
"""


def release_lock(connection, lock_key: str, owner_token: str) -> bool:
    """Atomically delete a lock if it is still held by `owner_token`.

    Args:
        connection: Redis connection
        lock_key (str): The Redis key for the lock
        owner_token (str): Token identifying the lock owner

    Returns:
        bool: True if the lock was deleted, False if it was absent or held by
            another owner (left untouched).
    """
    script = connection.register_script(RELEASE_LOCK_SCRIPT)
    return bool(script(keys=[lock_key], args=[owner_token]))


# A job is eligible when it declares no required capabilities or when every
# capability it requires is advertised by the worker. The stored value is a
# JSON encoded list (see Job.to_dict); parsing the bare quoted strings here
# avoids depending on the server's cjson build and on JSON escaping details.
_CAPABILITY_MATCH_LUA = """
local function job_is_eligible(job_prefix, job_id, worker_capabilities)
    local raw = redis.call('HGET', job_prefix .. job_id, 'required_capabilities')
    if not raw or raw == false or raw == '' then
        return true
    end
    -- raw looks like ["printer","pdf"]; split on double quotes to get the entries
    local required = {}
    for token in string.gmatch(raw, '"([^"]*)"') do
        required[token] = true
    end
    for capability, _ in pairs(required) do
        local found = false
        for i = 1, #worker_capabilities do
            if worker_capabilities[i] == capability then
                found = true
                break
            end
        end
        if not found then
            return false
        end
    end
    return true
end
"""

# Non-blocking dequeue of the first eligible job.
# KEYS = queue keys, followed by the intermediate queue key for single-queue
#        setups (eligible jobs are moved there like the existing LMOVE path).
# ARGV[1] = "1" when the last KEY is the intermediate queue key, "0" otherwise
# ARGV[2] = job hash key prefix (e.g. "rq:job:")
# ARGV[3..] = capabilities advertised by the worker
# Returns {queue_key, job_id} or false when nothing eligible is available.
DEQUEUE_CAPABILITIES_SCRIPT = (
    _CAPABILITY_MATCH_LUA
    + """
local has_intermediate = ARGV[1] == '1'
local job_prefix = ARGV[2]
local worker_capabilities = {}
for i = 3, #ARGV do
    worker_capabilities[i - 2] = ARGV[i]
end

local intermediate_key = false
local num_queues = #KEYS
if has_intermediate then
    intermediate_key = KEYS[#KEYS]
    num_queues = #KEYS - 1
end

for q = 1, num_queues do
    local queue_key = KEYS[q]
    -- Fast path: an eligible head is popped in O(1), like LPOP/LMOVE.
    local head = redis.call('LINDEX', queue_key, 0)
    if head and job_is_eligible(job_prefix, head, worker_capabilities) then
        redis.call('LPOP', queue_key)
        if intermediate_key then
            redis.call('RPUSH', intermediate_key, head)
        end
        return {queue_key, head}
    end
    -- Slow path: scan past ineligible head jobs; they stay exactly where they are.
    if head then
        local entries = redis.call('LRANGE', queue_key, 0, -1)
        for index, job_id in ipairs(entries) do
            if job_is_eligible(job_prefix, job_id, worker_capabilities) then
                redis.call('LREM', queue_key, 1, job_id)
                if intermediate_key then
                    redis.call('RPUSH', intermediate_key, job_id)
                end
                return {queue_key, job_id}
            end
        end
    end
end
return false
"""
)

# Restore a blocking pop that turned out to be ineligible, undoing the
# intermediate-queue move when BLMOVE was used, then atomically take the
# first eligible job across all queues.
# KEYS[1] = queue key the blocking pop returned
# KEYS[2] = job id popped by BLPOP/BLMOVE (still missing from the queue)
# KEYS[3] = intermediate queue key (empty string when BLPOP was used)
# KEYS[4..] = all queue keys to scan (includes the popped queue)
# ARGV[1] = job hash key prefix
# ARGV[2..] = capabilities advertised by the worker
# Returns {queue_key, job_id} or false; on false the popped job is back at the
# head of its queue (and removed from the intermediate queue) and every queue
# only contains ineligible jobs.
RESTORE_AND_DEQUEUE_CAPABILITIES_SCRIPT = (
    _CAPABILITY_MATCH_LUA
    + """
local job_prefix = ARGV[1]
local popped_queue = KEYS[1]
local popped_job = KEYS[2]
local intermediate_key = KEYS[3]
local worker_capabilities = {}
for i = 2, #ARGV do
    worker_capabilities[i - 1] = ARGV[i]
end

-- Undo the blocking pop: restore the head and drop the intermediate copy.
redis.call('LPUSH', popped_queue, popped_job)
if intermediate_key ~= '' then
    redis.call('LREM', intermediate_key, 1, popped_job)
end

for q = 4, #KEYS do
    local queue_key = KEYS[q]
    local head = redis.call('LINDEX', queue_key, 0)
    if head and job_is_eligible(job_prefix, head, worker_capabilities) then
        redis.call('LPOP', queue_key)
        return {queue_key, head}
    end
    if head then
        local entries = redis.call('LRANGE', queue_key, 0, -1)
        for index, job_id in ipairs(entries) do
            if job_is_eligible(job_prefix, job_id, worker_capabilities) then
                redis.call('LREM', queue_key, 1, job_id)
                return {queue_key, job_id}
            end
        end
    end
end
return false
"""
)

_registered_dequeue_scripts: dict[Any, Any] = {}


def _get_dequeue_scripts(connection):
    """Get or create the registered capability dequeue scripts for a connection."""
    if connection not in _registered_dequeue_scripts:
        _registered_dequeue_scripts[connection] = (
            connection.register_script(DEQUEUE_CAPABILITIES_SCRIPT),
            connection.register_script(RESTORE_AND_DEQUEUE_CAPABILITIES_SCRIPT),
        )
    return _registered_dequeue_scripts[connection]


def dequeue_eligible_job(connection, queue_keys, intermediate_queue_key, job_key_prefix, capabilities):
    """Non-blocking pop of the first job whose required capabilities are met.

    Jobs without requirements are always eligible. Ineligible jobs are never
    removed from their queue, so later eligible jobs are not blocked by an
    unmatchable head. The whole selection runs in one atomic Lua script.

    Args:
        connection: Redis connection
        queue_keys (Sequence[str]): Queue keys to scan in order
        intermediate_queue_key (Optional[str]): Intermediate queue key used when
            a single queue is given (Redis >= 6.2 LMOVE semantics); None otherwise
        job_key_prefix (str): Prefix of job hash keys (e.g. "rq:job:")
        capabilities (Sequence[str]): Capabilities advertised by the worker

    Returns:
        Optional[Tuple[str, str]]: (queue_key, job_id) or None when nothing eligible
    """
    dequeue_script, _ = _get_dequeue_scripts(connection)
    keys = list(queue_keys)
    has_intermediate = intermediate_queue_key is not None
    if has_intermediate:
        keys = [*keys, intermediate_queue_key]
    result = dequeue_script(
        keys=keys,
        args=['1' if has_intermediate else '0', job_key_prefix, *capabilities],
    )
    if not result:
        return None
    queue_key, job_id = result
    return queue_key, job_id


def restore_and_dequeue_eligible_job(
    connection, popped_queue_key, popped_job_id, intermediate_queue_key, queue_keys, job_key_prefix, capabilities
):
    """Restore an ineligible blocking pop and atomically take an eligible job.

    The blocking command (BLPOP/BLMOVE) already removed `popped_job_id` from
    `popped_queue_key` (BLMOVE additionally put it in the intermediate queue);
    this script puts it back at the head, removes the intermediate copy and
    then performs the same eligibility scan as `dequeue_eligible_job`.

    Args:
        connection: Redis connection
        popped_queue_key (str): Queue key the blocking pop returned
        popped_job_id (str): Job id returned by the blocking pop
        intermediate_queue_key (Optional[str]): Intermediate queue key used by
            BLMOVE; None for the BLPOP path
        queue_keys (Sequence[str]): All queue keys to scan (includes popped queue)
        job_key_prefix (str): Prefix of job hash keys (e.g. "rq:job:")
        capabilities (Sequence[str]): Capabilities advertised by the worker

    Returns:
        Optional[Tuple[str, str]]: (queue_key, job_id) or None when nothing eligible
    """
    _, restore_script = _get_dequeue_scripts(connection)
    result = restore_script(
        keys=[popped_queue_key, popped_job_id, intermediate_queue_key or '', *queue_keys],
        args=[job_key_prefix, *capabilities],
    )
    if not result:
        return None
    queue_key, job_id = result
    return queue_key, job_id
