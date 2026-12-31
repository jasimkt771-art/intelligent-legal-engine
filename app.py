
import streamlit as st
import uuid

from retrieval import get_context
from memory import (
    get_memory,
    fetch_session_messages,
    get_recent_sessions,
    save_turn,
)
from cache import connect_to_cache, check_cache, save_to_cache
from llm import generate_response

from auth import (
    initialize_auth,
    get_current_user,
    render_auth_page,
    sign_out,
)


# Main Streamlit application.
# Handles authentication, chat interface, memory, caching,
# retrieval, and LLM response generation.


def initialize_connections():
    """
    Initialize Redis and Pinecone connections.
    """
    try:
        redis_client, cache_index = connect_to_cache()
        return redis_client, cache_index

    except Exception as e:
        print(
            f"Connection error "
            f"(initialize_connections[app.py]):\n{e}"
        )
        raise


def load_chat_history(session_id):
    """
    Display all previous messages from the selected conversation.
    """
    try:
        if not isinstance(session_id, str):
            raise TypeError("Session ID must be a string.")

        history = fetch_session_messages(session_id)

        if not isinstance(history, list):
            raise TypeError("History must be a list.")

        for turn in history:
            with st.chat_message("user"):
                st.write(turn["user_query"])

            with st.chat_message("assistant"):
                st.write(turn["bot_response"])

    except (TypeError, KeyError) as e:
        print(
            f"Invalid chat history "
            f"(load_chat_history[app.py]):\n{e}"
        )
        raise

    except Exception as e:
        print(
            f"Error loading chat history "
            f"(load_chat_history[app.py]):\n{e}"
        )
        raise

    return len(history)


def build_retrieval_query(query, history):
    """
    Build a retrieval query using the current question
    and recent conversation history.
    """
    if not isinstance(query, str):
        raise TypeError("Query must be a string.")

    if not isinstance(history, str):
        raise TypeError("History must be a string.")

    if not history.strip():
        return query

    lines = history.splitlines()
    message_starts = []

    for i in range(len(lines)):
        if lines[i].startswith(("User:", "Assistant:")):
            message_starts.append(i)

    messages = []

    for i in range(len(message_starts)):
        start = message_starts[i]
        end = (
            message_starts[i + 1]
            if i + 1 < len(message_starts)
            else len(lines)
        )

        messages.append("\n".join(lines[start:end]).strip())

    # Keep the previous three exchanges (up to six messages).
    recent_messages = messages[-6:]
    recent_history = "\n\n".join(recent_messages)

    retrieval_query = f"""
Current User Question:
{query}

Recent Conversation (up to 3 exchanges):
{recent_history}
    """.strip()

    print("\n==== Current Retrieval Query ====\n\n", retrieval_query)

    return retrieval_query


def process_query(query, session_id, redis_client, cache_index, has_history):
    """
    Process a legal question through cache, memory, retrieval,
    and LLM generation.
    """
    try:
        if not isinstance(query, str):
            raise TypeError("Query must be a string.")

        if not isinstance(session_id, str):
            raise TypeError("Session ID must be a string.")

        response = None

        # First, check whether a similar answer is already cached.
        if not has_history:
            response = check_cache(redis_client, cache_index, query)

        if response:
            print(
                f"\nCached\nQuery:\n{query}"
                f"\n\nWITH\n\nResponse:\n{response}\n"
            )

            # Save the cached answer to the current user's conversation.
            save_turn(session_id, query, response)

            return response

        # Load history only if the chat has any.
        history = ""
        if has_history:
            history = get_memory(session_id)

        retrieval_query = build_retrieval_query(query, history)

        # Retrieve relevant legal document sections.
        contexts = get_context(retrieval_query)

        print("\nResponse is from LLM\n")

        # Generate the answer and follow-up classification.
        llm_result, attempts = generate_response(
            query,
            contexts,
            history,
        )

        response = llm_result["answer"]
        is_follow_up = llm_result["is_follow_up"]

        print(f"Final follow-up classification: {is_follow_up}\n")

        # Save the answer to the authenticated user's conversation.
        # If this fails, propagate the error instead of silently
        # continuing as though the conversation was saved.
        save_turn(session_id, query, response)

        print(
            f"Saved \nQuery: {query} \nAND\n Response: {response} \nto chat_history "
            f"for session_id: {session_id}\n"
        )

        # Cache only independent questions.
        # Cache failure must not prevent displaying the generated answer.
        REFUSAL = "The answer cannot be determined from the retrieved context."
        real_answer = response != REFUSAL

        if not has_history and real_answer:
            try:
                print("\nQuery is not a follow-up. Saving to cache.\n")

                save_to_cache(
                    redis_client,
                    cache_index,
                    query,
                    response,
                )

            except Exception as e:
                print(
                    f"Cache unavailable; response was not cached "
                    f"(process_query[app.py]):\n{e}"
                )

        else:
            print(
                "\nQuery is a follow-up, so it is not being cached.\n"
            )

        print(f"Total number of attempts: {attempts}\n")

        return response

    except Exception as e:
        print(
            f"Error generating response "
            f"(process_query[app.py]):\n{e}"
        )
        raise


def render_sidebar():
    """
    Display previous conversations and the logout button.
    """
    selected_session = None
    new_chat_clicked = False

    with st.sidebar:
        st.header("Chats")

        if st.button("+ New Chat"):
            new_chat_clicked = True

        st.divider()

        st.markdown(
            "<h2 style='margin-top: -25px; margin-bottom: 20px; "
            "font-size: 28px;'>Previous Chats</h2>",
            unsafe_allow_html=True,
        )

        try:
            sessions = get_recent_sessions(limit=5)

            for session in sessions:
                session_id = session["session_id"]
                first_query = session["first_query"]

                if st.button(
                    first_query,
                    key=f"chat_{session_id}",
                    use_container_width=True,
                ):
                    selected_session = session_id

        except Exception as e:
            print(
                f"Error loading recent chats "
                f"(render_sidebar[app.py]):\n{e}"
            )
            st.error("Could not load previous chats.")

        st.divider()

        # Log out the authenticated user.
        if st.button("Logout", use_container_width=True):
            sign_out()

            # Start with a fresh conversation after logout.
            st.session_state.pop("session_id", None)

            st.rerun()

    return new_chat_clicked, selected_session


def render_chat_application(user):
    """
    Display the authenticated user's legal chat application.
    """
    st.title("⚖️ Intelligent Legal Engine")

    redis_client, cache_index = initialize_connections()

    # Create a new conversation ID if one does not exist.
    if "session_id" not in st.session_state:
        st.session_state.session_id = str(uuid.uuid4())

        print("\n======= New Conversation ======")
        print("New Session ID:", st.session_state.session_id)

    new_chat_clicked, selected_session = render_sidebar()

    if new_chat_clicked:
        st.session_state.session_id = str(uuid.uuid4())

        print("\n======= New Conversation (Button) ======")
        print("New Session ID:", st.session_state.session_id)

        st.rerun()

    elif selected_session:
        st.session_state.session_id = selected_session

        print("\n======= Session Selected ======")
        print("Selected Session ID:", st.session_state.session_id)

        st.rerun()

    session_id = st.session_state.session_id

    print("\n======= New Sub-Conversation ======")
    print("Current Session ID:", session_id)

    # Display previous messages from this conversation.
    turn_count = load_chat_history(session_id)
    has_history = turn_count > 0

    query = st.chat_input("Ask a legal question...")

    if query:
        with st.chat_message("user"):
            st.write(query)

        try:
            response = process_query(
                query,
                session_id,
                redis_client,
                cache_index,
                has_history
            )

        except Exception as e:
            print(
                f"Query processing failed "
                f"(render_chat_application[app.py]):\n{e}"
            )

            st.error(
                "Something went wrong while processing your question. "
                "Please try again."
            )
            return

        with st.chat_message("assistant"):
            st.write(response)


def main():
    """
    Run the application after verifying user authentication.
    """
    try:
        st.set_page_config(
            page_title="Intelligent Legal Engine",
            page_icon="⚖️",
            layout="wide",
        )

        # Initialize the authenticated Supabase connection.
        initialize_auth()

        # Verify whether a user is currently logged in.
        user = get_current_user()

        if user is None:
            # Unauthenticated users can only access login/register.
            render_auth_page()
            return

        # Display the chat application only for authenticated users.
        render_chat_application(user)

    except Exception as e:
        print(
            f"Application error "
            f"(main[app.py]):\n{e}"
        )

        st.error(
            "The application encountered an error. "
            "Please try again later."
        )


if __name__ == "__main__":
    main()
