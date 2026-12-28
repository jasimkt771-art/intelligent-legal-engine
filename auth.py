
import streamlit as st

from supabase import create_client

# gotrue = Supabase auth library, AuthApiError handles auth operation errors
from supabase_auth.errors import AuthApiError

from config import SUPABASE_URL, SUPABASE_KEY


def initialize_auth():
    """
    Create the Supabase connection once per Streamlit session.
    Reuse the same connection during subsequent reruns.
    """
    try:
        if not SUPABASE_URL or not SUPABASE_KEY:
            raise ValueError("Supabase URL or key is missing from configuration.")

        if "supabase" not in st.session_state:
            st.session_state["supabase"] = create_client(
                SUPABASE_URL,
                SUPABASE_KEY
            )

# st.session_state
# │
# ├── supabase
# │   │
# │   └── Supabase Client object
# │       │
# │       └── auth
# │           │
# │           └── Stored authentication session
# │               ├── access_token
# │               ├── refresh_token
# │               ├── expires_at
# │               └── user
# │                   ├── id
# │                   └── email
# │
# ├── current_user
# │   ├── id
# │   └── email
# │
# ├── session_id
# │
# ├── login_email
# ├── login_password
# │
# ├── register_email
# ├── register_password
# └── confirm_password

        return st.session_state["supabase"]


    except (ValueError, Exception) as e:
        print(f"Error initializing Supabase connection (initialize_auth[auth.py]):\n{e}")
        raise


def sign_up(email, password):
    """
    Register a new user with Supabase Auth.
    """
    if not isinstance(email, str) or not isinstance(password, str):
        raise TypeError("Email and password must be strings.")

    email = email.strip().lower()

    if not email or not password:
        return False, "Please enter both email and password."

    if "@" not in email or " " in email:
        return False, "Please enter a valid email address."

    try:
        supabase = initialize_auth()

        response = supabase.auth.sign_up({
            "email": email,
            "password": password
        })

# Response object hierarchy:
#
# response (AuthResponse)
# │
# ├── user (User object)
# │   ├── id
# │   ├── email
# │   ├── phone
# │   ├── app_metadata
# │   ├── user_metadata
# │   ├── aud
# │   ├── role
# │   ├── created_at
# │   ├── updated_at
# │   ├── email_confirmed_at
# │   ├── phone_confirmed_at
# │   ├── confirmation_sent_at
# │   ├── last_sign_in_at
# │   └── ...other user fields
# │
# └── session
#     │
#     ├── access_token
#     ├── refresh_token
#     ├── token_type
#     ├── expires_in
#     ├── expires_at
#     │
#     └── user (User object)
#         ├── id
#         ├── email
#         ├── phone
#         ├── app_metadata
#         ├── user_metadata
#         ├── aud
#         ├── role
#         ├── created_at
#         ├── updated_at
#         └── ...other user fields

        if response.user is None or response.session is None:
            return False, "Registration failed. Please try again."

        user = response.user

        st.session_state["current_user"] = {
            "id": user.id,
            "email": user.email
        }

        return True, "Registration successful. You are now logged in."

    except AuthApiError as e:
        return False, f"Registration failed: {e}"

    except Exception as e:
        print(f"Unexpected error during registration (sign_up[auth.py]):\n{e}")
        raise


def sign_in(email, password):
    """
    Authenticate an existing user using email and password.
    """
    if not isinstance(email, str) or not isinstance(password, str):
        raise TypeError("Email and password must be strings.")

    email = email.strip().lower()

    if not email or not password:
        return False, "Please enter both email and password."

    if "@" not in email or " " in email:
        return False, "Please enter a valid email address."

    try:
        supabase = initialize_auth()

        response = supabase.auth.sign_in_with_password({
            "email": email,
            "password": password
        })

        if response.user is None or response.session is None:
            return False, "Login failed. Please verify your email and try again."

        user = response.user

        st.session_state["current_user"] = {
            "id": user.id,
            "email": user.email
        }

        return True, "Login successful."

    except AuthApiError as e:
        return False, f"Login failed: {e}"

    except Exception as e:
        print(f"Unexpected error during login (sign_in[auth.py]):\n{e}")
        raise


def get_current_user():
    """
    Check whether the current Streamlit session has a valid authenticated user.
    """
    try:
        supabase = initialize_auth()

        # Retrieves the locally stored session
        session = supabase.auth.get_session()

# Session object hierarchy:
#
# session
# │
# ├── access_token
# ├── refresh_token
# ├── token_type
# ├── expires_in
# ├── expires_at
# │
# └── user
#     │
#     ├── id
#     ├── email
#     ├── role
#     └── ...other user information

        if session is None:
            st.session_state.pop("current_user", None)
            return None

        # Verify the session's user access token like check if its invalid/expired and also identifies associated user and retrieve authenticated user info.
        response = supabase.auth.get_user()

        if response.user is None:
            st.session_state.pop("current_user", None)
            return None

        user = response.user

        user_data = {
            "id": user.id,
            "email": user.email
        }

        st.session_state["current_user"] = user_data

        return user_data

    except AuthApiError:
        # An invalid or expired session should not be treated as authenticated.
        st.session_state.pop("current_user", None)
        return None

    except Exception as e:
        print(f"Error checking current user (get_current_user[auth.py]):\n{e}")
        raise


def sign_out():
    """
    Log out the current user and clear authentication information.
    """
    try:
        supabase = initialize_auth()

        supabase.auth.sign_out()

        st.session_state.pop("current_user", None)

        return True

    except Exception as e:
        print(f"Error logging out user (sign_out[auth.py]):\n{e}")
        raise


def render_auth_page():
    """
    Display the login and registration forms.
    """
    st.title("Legal Engine")
    st.subheader("Welcome")

    login_tab, register_tab = st.tabs(["Login", "Register"])

    with login_tab:
        st.subheader("Login")

        with st.form("login_form"):
            email = st.text_input("Email", key="login_email")
            password = st.text_input(
                "Password",
                # Hides characters entered by user.
                type="password",
                key="login_password"
            )

            login_button = st.form_submit_button("Login")

        if login_button:
            success, message = sign_in(email, password)

            if success:
                st.success(message)
                st.rerun()
            else:
                st.error(message)

    with register_tab:
        st.subheader("Create an account")

        with st.form("register_form"):
            email = st.text_input("Email", key="register_email")
            password = st.text_input(
                "Password",
                type="password",
                key="register_password"
            )
            confirm_password = st.text_input(
                "Confirm password",
                type="password",
                key="confirm_password"
            )

            register_button = st.form_submit_button("Register")

        if register_button:
            if password != confirm_password:
                st.error("Passwords do not match.")

            else:
                success, message = sign_up(email, password)

                if success:
                    st.success(message)
                else:
                    st.error(message)


def main():
    """
    Run the authentication interface.
    """
    try:
        initialize_auth()

        user = get_current_user()

        if user:
            st.title("Legal Engine")
            st.success(f"Welcome, {user['email']}!")

            if st.button("Logout"):
                sign_out()
                st.rerun()

        else:
            render_auth_page()

    except Exception as e:
        print(f"\nError running authentication application (main[auth.py]):\n{e}")
        st.error("Something went wrong. Please try again.")


if __name__ == "__main__":
    main()