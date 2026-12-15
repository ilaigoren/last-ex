"""Run archive: every live session in its own folder under ``outputs/runs/`` with a ``run_meta.json``.

``archive``  - run ids, ``run_meta.json`` (read / write / user fields), the live-mode recorder,
               importing an unarchived ``outputs/live`` session, phone-video attachments.
``metrics``  - telemetry from ``diagnostics.csv`` / ``log.csv``, event spans and summary KPIs.
``report``   - the Markdown analysis summary of one run.

Nothing here runs per frame: the live loop only sees a different output folder.
"""
