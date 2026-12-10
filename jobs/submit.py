"""Submit a script as an ML Job: python submit.py <script.py> <compute_pool>"""
import sys
from sf import session
from snowflake.ml import jobs

s = session()
j = jobs.submit_file(sys.argv[1], sys.argv[2], stage_name="SYNTHETIC_STORE_DATA.KUMO_TESTING.JOB_STAGE",
                     pip_requirements=["snowflake-ml-python==2.12.0", "structured-data-models>=0.3,<1"], external_access_integrations=["ALLOW_ALL_INTEGRATION"],
                     session=s, database="SYNTHETIC_STORE_DATA", schema="KUMO_TESTING")
print("JOB", j.id, flush=True)
