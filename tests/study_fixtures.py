"""Study seeding for the platform tests, writing a validated roster through the runtime database."""

import json
import sqlite3
import uuid

from socrates.web.platform import StudyInput


def seed_study(client, payload):
    value = StudyInput(**payload).model_dump()
    if value['mode'] == 'interactive':
        value['protocol'] = 'interactive-crossover' if value.get('control_policy') else 'interactive-review'
    else:
        value['protocol'] = 'step-timing'
    identifier = uuid.uuid4().hex
    with sqlite3.connect(client.runtime_db) as conn:
        conn.execute('INSERT INTO platform_studies VALUES (?,?)', (identifier, json.dumps(value)))
    return identifier
