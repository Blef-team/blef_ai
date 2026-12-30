import boto3
import json
import logging

from cfr_ai import agent
logger = logging.getLogger()
logger.setLevel(logging.INFO)


lambda_client = boto3.client('lambda')

BET = 0


def agent_state(state):
    """The move request as the strategies know it. Teammates see each other's cards
    and answer for each other's guesses, so a side is one player with a pooled hand."""
    side_of = {player["nickname"]: player["team"] or player["nickname"] for player in state["players"]}
    n_cards = {}
    for player in state["players"]:
        side = side_of[player["nickname"]]
        n_cards[side] = n_cards.get(side, 0) + int(player["n_cards"])
    our_side = side_of[state["cp_nickname"]]
    return {
        "cp_nickname": our_side,
        "players": [{"nickname": side, "n_cards": n} for side, n in n_cards.items()],
        "history": [{"action_id": event["set_id"]}
                    for event in state["history"] if event["type"] == BET],
        "hands": [{"nickname": our_side,
                   "hand": [{"value": card["rank"], "colour": card["suit"]}
                            for hand in state["hands"] if side_of[hand["nickname"]] == our_side
                            for card in hand["hand"]]}],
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
    game = agent_state(event["state"])
    action = agent.determine_action(game)
    logger.info('## ACTION')
    logger.info(action)
    assert is_legal(action, game["history"])

    call_play(action, event["player_uuid"], event["game_uuid"])
