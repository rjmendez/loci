-- extract: meta
-- Server version only.
SELECT json_build_object('pg_version', current_setting('server_version'))::text;
