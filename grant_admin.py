import os
import sys

# Ensure project root is on sys.path when running this script directly
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

# Import your Flask app, db instance, and User model
# Update the module name if your main Flask file is named something other than app.py
from app import app, db, User


def grant_admin(email: str) -> None:
    normalized_email = email.strip()
    with app.app_context():
        user = User.query.filter_by(email=normalized_email).first()
        if user is None:
            print(f"No user found with email: {normalized_email}")
            all_users = User.query.all()
            if all_users:
                print("Existing users in database:")
                for u in all_users:
                    print(f"  - id={u.id}, email={u.email}, role={getattr(u, 'role', None)}")
            else:
                print("The users table is currently empty. Register an account in the app first.")
            return

        user.role = "admin"
        db.session.commit()
        print(f"Success: Granted 'admin' role to {user.email} (id={user.id}).")


if __name__ == "__main__":
    target_email = "danieljohnmahinay47@gmail.com"
    grant_admin(target_email)