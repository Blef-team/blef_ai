import boto3
import json
import logging

from cfr_ai import agent
logger = logging.getLogger()
logger.setLevel(logging.INFO)


lambda_client = boto3.client('lambda')

BET = 0


def parse_event(event):
    # Basic input validation
    if not isinstance(event, dict):
        return False

    # Handle both direct triggers and API Gateway
    body = event.get("body", event)
    if isinstance(body, str):
        try:
            body = json.loads(body)
        except ValueError:
            return None
    path_params = event.get("pathParameters", {})
    query_params = event.get("queryStringParameters", {})
    body.update(path_params)
    body.update(query_params)
    return body


def agent_state(state):
    nickname = state["cp_nickname"]
    return {
        "cp_nickname": nickname,
        "players": state["players"],
        "history": [{"action_id": event["set_id"]}
                    for event in state["history"] if event["type"] == BET],
        "hands": [{"nickname": nickname,
                   "hand": [{"value": card["rank"], "colour": card["suit"]}
                            for card in hand["hand"]]}
                  for hand in state["hands"] if hand["nickname"] == nickname],
    }


def is_legal(action, history):
    if action not in range(89):
        return False
    if not history and action == 88 or history and action <= history[-1]["action_id"]:
        return False
    return True


def call_play(action, aiagent_player_uuid, game_uuid):
    """
        Invoke blef-play asynchronously
    """
    payload = {
        "sub_actions": [],
        "final_action": {"kind": "check"} if action == 88 else {"kind": "bet", "set_id": action},
        "player_uuid": aiagent_player_uuid,
        "game_uuid": game_uuid
    }
    logger.info('## PAYLOAD')
    logger.info(payload)
    return lambda_client.invoke(
        FunctionName='blef-play',
        InvocationType='Event',
        Payload=json.dumps(payload)
        )


def lambda_handler(event, context):
    logger.info('## EVENT')
    logger.info(event)
    request = parse_event(event)
    logger.info('## REQUEST')
    logger.info(request)
    assert request

    game = agent_state(request["state"])
    action = agent.determine_action(game)
    logger.info('## ACTION')
    logger.info(action)
    assert is_legal(action, game["history"])

    call_play(action, request["player_uuid"], request["game_uuid"])
    message = "Action made"
    return {
        'statusCode': 200,
        'body': json.dumps({"message": message})
    }
