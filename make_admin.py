from app import app
from models import db, User

with app.app_context():
    user = User.query.filter_by(
        email="danieljohnmahinay47@gmail.com"
    ).first()
 
    if user:
        user.role = "admin"
        db.session.commit()
        print("SUCCESS: User is now an Admin!")
    else:
        print("User not found.")

