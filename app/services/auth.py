import os
from datetime import UTC, datetime, timedelta

import jwt
from pwdlib import PasswordHash
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.database import User
from app.schemas import Account, Credentials, Token

passwords = PasswordHash.recommended()
secret = os.environ["JWT_SECRET"]
if len(secret.encode()) < 32:
    raise ValueError("JWT_SECRET должен содержать не менее 32 байт")


def register(db: Session, data: Credentials) -> Account | None:
    user = User(
        username=data.username, password_hash=passwords.hash(data.password.get_secret_value())
    )
    db.add(user)
    try:
        db.commit()
    except IntegrityError:
        db.rollback()
        return None
    return Account(id=user.id, username=user.username)


def login(db: Session, data: Credentials) -> Token | None:
    user = db.scalar(select(User).where(User.username == data.username))
    if user is None or not passwords.verify(data.password.get_secret_value(), user.password_hash):
        return None
    claims = {"sub": str(user.id), "exp": datetime.now(UTC) + timedelta(hours=1)}
    return Token(access_token=jwt.encode(claims, secret, algorithm="HS256"))


def authenticate(db: Session, token: str) -> User | None:
    try:
        claims = jwt.decode(
            token, secret, algorithms=["HS256"], options={"require": ["sub", "exp"]}
        )
        user_id = int(claims["sub"])
    except (jwt.InvalidTokenError, ValueError):
        return None
    return db.get(User, user_id)
