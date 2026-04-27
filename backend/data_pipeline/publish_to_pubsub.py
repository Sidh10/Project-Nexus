"""
Pub/Sub Publisher for Project Nexus Mock Events

This script reads from 'mock_events.jsonl' (tailing the file as new events are added)
and publishes them to the Google Cloud Pub/Sub topic "supply-chain-events".

Instructions for local emulator testing:
1. Start the Pub/Sub emulator:
   gcloud beta emulators pubsub start --project=nexus-local

2. In the terminal where you will run this script, set the emulator host:
   # On Windows (PowerShell):
   $env:PUBSUB_EMULATOR_HOST="localhost:8085"
   $env:PUBSUB_PROJECT_ID="nexus-local"
   
   # On macOS/Linux:
   export PUBSUB_EMULATOR_HOST=localhost:8085
   export PUBSUB_PROJECT_ID=nexus-local

3. Run the publisher:
   python publish_to_pubsub.py

To use a real GCP project:
1. Authenticate with GCP:
   gcloud auth application-default login
   
   OR set the credentials manually:
   # Windows
   $env:GOOGLE_APPLICATION_CREDENTIALS="C:\path\to\service-account-file.json"
   $env:PUBSUB_PROJECT_ID="your-real-gcp-project-id"
   
   # macOS/Linux
   export GOOGLE_APPLICATION_CREDENTIALS="/path/to/service-account-file.json"
   export PUBSUB_PROJECT_ID="your-real-gcp-project-id"
"""

import os
import time
import json
import logging
from google.cloud import pubsub_v1
from google.api_core.exceptions import AlreadyExists, NotFound

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Configuration
PROJECT_ID = os.environ.get("PUBSUB_PROJECT_ID", "nexus-local")
TOPIC_ID = "supply-chain-events"
FILE_PATH = "mock_events.jsonl"

def setup_pubsub():
    """Initializes the Pub/Sub publisher and ensures the topic exists."""
    publisher = pubsub_v1.PublisherClient()
    topic_path = publisher.topic_path(PROJECT_ID, TOPIC_ID)
    
    try:
        # Check if topic exists by trying to get it
        publisher.get_topic(request={"topic": topic_path})
        logger.info(f"Topic {topic_path} already exists.")
    except NotFound:
        # Create topic if it does not exist (useful for emulator)
        try:
            logger.info(f"Creating topic {topic_path}...")
            publisher.create_topic(request={"name": topic_path})
            logger.info("Topic created successfully.")
        except AlreadyExists:
            pass
    except Exception as e:
        logger.error(f"Error accessing/creating Pub/Sub topic: {e}")
        raise
        
    return publisher, topic_path

def tail_file(file_path):
    """Generator that yields new lines added to a file (like 'tail -f')."""
    with open(file_path, "r") as f:
        # Go to the end of the file
        f.seek(0, os.SEEK_END)
        logger.info(f"Tailing file {file_path} for new events...")
        while True:
            line = f.readline()
            if not line:
                time.sleep(0.5)
                continue
            yield line

def publish_messages():
    """Reads events from the file and publishes them to Pub/Sub."""
    if not os.path.exists(FILE_PATH):
        # Create the file if it doesn't exist yet so we can tail it
        open(FILE_PATH, 'a').close()
        
    try:
        publisher, topic_path = setup_pubsub()
    except Exception:
        logger.critical("Failed to initialize Pub/Sub client. Exiting.")
        return

    logger.info(f"Publishing messages to {topic_path}...")
    
    try:
        for line in tail_file(FILE_PATH):
            line = line.strip()
            if not line:
                continue
                
            try:
                # Validate JSON before publishing
                json_data = json.loads(line)
                
                # Data must be a bytestring
                data_str = json.dumps(json_data)
                data_bytes = data_str.encode("utf-8")
                
                # Publish the message
                future = publisher.publish(topic_path, data_bytes)
                message_id = future.result(timeout=10)
                logger.info(f"Published event {json_data.get('event_type')} - Message ID: {message_id}")
                
            except json.JSONDecodeError as e:
                logger.error(f"Failed to parse JSON: {e} - Line: {line}")
            except Exception as e:
                logger.error(f"Error publishing message: {e}")
                
    except KeyboardInterrupt:
        logger.info("\nPublisher stopped.")

if __name__ == "__main__":
    publish_messages()
