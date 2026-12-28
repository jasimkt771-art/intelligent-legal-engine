
from auth import initialize_auth, get_current_user


# Handles persistent conversation memory using the authenticated
# Supabase connection from auth.py.


def get_authenticated_context():
    """
    Retrieve the authenticated Supabase connection and user ID.
    """
    try:
        client = initialize_auth()
        user = get_current_user()

        if user is None:
            raise PermissionError("User must be logged in to access chat history.")

        user_id = user["id"]

        if not user_id:
            raise ValueError("Authenticated user ID is missing.")

        return client, user_id

    except Exception as e:
        print(
            f"Error retrieving authenticated context "
            f"(get_authenticated_context[memory.py]):\n{e}"
        )
        raise


def fetch_history(session_id):
    """
    Retrieve the five most recent messages from a user's conversation.
    Used to provide conversation context to the LLM.
    """
    try:
        if not isinstance(session_id, str):
            raise TypeError("Session ID must be a string.")

        if not session_id.strip():
            raise ValueError("Session ID cannot be empty.")

        client, user_id = get_authenticated_context()

        response = (
            client.table("chat_history")
            .select("*")
            .eq("user_id", user_id)
            .eq("session_id", session_id)
            .order("created_at", desc=True)
            .limit(5)
            .execute()
        )

        if response.data is None:
            return []

        return response.data

    except TypeError as e:
        print(
            f"Invalid session ID for history retrieval "
            f"(fetch_history[memory.py]):\n{e}"
        )
        raise

    except ValueError as e:
        print(
            f"Invalid input for history retrieval "
            f"(fetch_history[memory.py]):\n{e}"
        )
        raise

    except Exception as e:
        print(
            f"Error fetching chat history "
            f"(fetch_history[memory.py]):\n{e}"
        )
        raise


def get_recent_sessions(limit=5):
    """
    Retrieve the most recently active conversations of the logged-in user.
    Used to display recent conversations in the sidebar.
    """
    try:
        if not isinstance(limit, int) or isinstance(limit, bool):
            raise TypeError("Limit must be an integer.")

        if limit <= 0:
            raise ValueError("Limit must be greater than zero.")

        client, user_id = get_authenticated_context()

        response = (
            client.table("chat_history")
            .select("session_id, user_query, created_at")
            .eq("user_id", user_id)
            .order("created_at", desc=True)
            .execute()
        )

        if response.data is None:
            return []

        sessions = {}

        for row in response.data:
            session_id = row["session_id"]

            if session_id not in sessions:
                sessions[session_id] = {
                    "session_id": session_id,
                    "first_query": row["user_query"],
                    "latest_activity": row["created_at"],
                }

            else:
                # Since records are newest-first, older rows
                # overwrite first_query until the oldest is reached.
                sessions[session_id]["first_query"] = row["user_query"]

        recent_sessions = list(sessions.values())

        recent_sessions.sort(
            key=lambda session: session["latest_activity"],
            reverse=True
        )

        return recent_sessions[:limit]

    except TypeError as e:
        print(
            f"Invalid input for recent session retrieval "
            f"(get_recent_sessions[memory.py]):\n{e}"
        )
        raise

    except ValueError as e:
        print(
            f"Invalid limit for recent session retrieval "
            f"(get_recent_sessions[memory.py]):\n{e}"
        )
        raise

    except Exception as e:
        print(
            f"Error fetching recent sessions "
            f"(get_recent_sessions[memory.py]):\n{e}"
        )
        raise


def fetch_session_messages(session_id):
    """
    Retrieve every message belonging to a specific user's conversation.
    Used to display previous messages in the chat interface.
    """
    try:
        if not isinstance(session_id, str):
            raise TypeError("Session ID must be a string.")

        if not session_id.strip():
            raise ValueError("Session ID cannot be empty.")

        client, user_id = get_authenticated_context()

        response = (
            client.table("chat_history")
            .select("*")
            .eq("user_id", user_id)
            .eq("session_id", session_id)
            .order("created_at", desc=False)
            .execute()
        )

        if response.data is None:
            return []

        return response.data

    except TypeError as e:
        print(
            f"Invalid session ID for full session retrieval "
            f"(fetch_session_messages[memory.py]):\n{e}"
        )
        raise

    except ValueError as e:
        print(
            f"Invalid input for full session retrieval "
            f"(fetch_session_messages[memory.py]):\n{e}"
        )
        raise

    except Exception as e:
        print(
            f"Error fetching session messages "
            f"(fetch_session_messages[memory.py]):\n{e}"
        )
        raise


def save_turn(session_id, user_query, bot_response):
    """
    Save one user query and its response with the authenticated user's ID.
    """
    try:
        if not isinstance(session_id, str):
            raise TypeError("Session ID must be a string.")

        if not isinstance(user_query, str):
            raise TypeError("User query must be a string.")

        if not isinstance(bot_response, str):
            raise TypeError("Bot response must be a string.")

        if not session_id.strip():
            raise ValueError("Session ID cannot be empty.")

        if not user_query.strip():
            raise ValueError("User query cannot be empty.")

        client, user_id = get_authenticated_context()

        client.table("chat_history").insert(
            {
                "user_id": user_id,
                "session_id": session_id,
                "user_query": user_query,
                "bot_response": bot_response,
            }
        ).execute()

    except TypeError as e:
        print(
            f"Invalid input for saving chat turn "
            f"(save_turn[memory.py]):\n{e}"
        )
        raise

    except ValueError as e:
        print(
            f"Invalid input for saving chat turn "
            f"(save_turn[memory.py]):\n{e}"
        )
        raise

    except Exception as e:
        print(
            f"Error saving chat turn "
            f"(save_turn[memory.py]):\n{e}"
        )
        raise


def format_history(history):
    """
    Convert database records into the conversation format used by the LLM.
    """
    try:
        if not isinstance(history, list):
            raise TypeError("History must be a list.")

        if not history:
            return ""

        # Database results are newest-first.
        # Reverse them to restore chronological order.
        history = list(reversed(history))

        formatted_history = ""

        for turn in history:
            try:
                user_query = turn["user_query"]
                bot_response = turn["bot_response"]

            except KeyError as e:
                print(
                    f"Missing required history field "
                    f"(format_history[memory.py]):\n{e}"
                )
                raise

            formatted_history += (
                f"User: {user_query}\n"
                f"Assistant: {bot_response}\n\n"
            )

        return formatted_history

    except TypeError as e:
        print(
            f"Invalid history input "
            f"(format_history[memory.py]):\n{e}"
        )
        raise

    except Exception as e:
        print(
            f"Error formatting chat history "
            f"(format_history[memory.py]):\n{e}"
        )
        raise


def get_memory(session_id):
    """
    Retrieve and format conversation history for use as LLM context.
    """
    try:
        history = fetch_history(session_id)
        formatted_history = format_history(history)

        return formatted_history

    except Exception as e:
        print(
            f"Error getting memory "
            f"(get_memory[memory.py]):\n{e}"
        )
        raise
