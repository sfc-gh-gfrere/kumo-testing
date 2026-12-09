import os
from snowflake.snowpark import Session
def session():
    tok = open(os.environ.get('SNOWFLAKE_TOKEN_FILE_PATH','/snowflake/session/token')).read().strip()
    return Session.builder.configs(dict(account=os.environ['SNOWFLAKE_ACCOUNT'], host=os.environ['SNOWFLAKE_HOST'],
        authenticator='oauth', token=tok, role=os.environ['SNOWFLAKE_ROLE'], warehouse=os.environ['SNOWFLAKE_WAREHOUSE'],
        database='SYNTHETIC_STORE_DATA', schema='KUMO_TESTING')).create()
