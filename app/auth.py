import os
from datetime import UTC, datetime, timedelta
from typing import Annotated

import jwt
from fastapi import APIRouter, Depends, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pwdlib import PasswordHash
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from app.database import Database, User
from app.schemas import Account, Credentials, Error, Token

router = APIRouter(tags=["Авторизация"])
passwords = PasswordHash.recommended()
bearer = HTTPBearer(bearerFormat="JWT", description="Вставьте access_token из POST /login.")
secret = os.environ["JWT_SECRET"]
if len(secret.encode()) < 32:
    raise ValueError("JWT_SECRET должен содержать не менее 32 байт")


@router.post(
    "/register", status_code=201, summary="Создать аккаунт", responses={400: {"model": Error}}
)
def register(data: Credentials, db: Database) -> Account:
    user = User(
        username=data.username, password_hash=passwords.hash(data.password.get_secret_value())
    )
    db.add(user)
    try:
        db.commit()
    except IntegrityError as exc:
        db.rollback()
        raise HTTPException(400, "Имя пользователя занято") from exc
    return Account(id=user.id, username=user.username)


@router.post("/login", summary="Получить JWT на один час", responses={401: {"model": Error}})
def login(data: Credentials, db: Database) -> Token:
    user = db.scalar(select(User).where(User.username == data.username))
    if user is None or not passwords.verify(data.password.get_secret_value(), user.password_hash):
        raise HTTPException(401, "Неверное имя или пароль", headers={"WWW-Authenticate": "Bearer"})
    claims = {"sub": str(user.id), "exp": datetime.now(UTC) + timedelta(hours=1)}
    return Token(access_token=jwt.encode(claims, secret, algorithm="HS256"))


def get_current_user(
    credentials: Annotated[HTTPAuthorizationCredentials, Depends(bearer)], db: Database
) -> User:
    error = HTTPException(401, "Недействительный токен", headers={"WWW-Authenticate": "Bearer"})
    try:
        claims = jwt.decode(
            credentials.credentials,
            secret,
            algorithms=["HS256"],
            options={"require": ["sub", "exp"]},
        )
        user_id = int(claims["sub"])
    except (jwt.InvalidTokenError, ValueError) as exc:
        raise error from exc
    user = db.get(User, user_id)
    if user is None:
        raise error
    return user


CurrentUser = Annotated[User, Depends(get_current_user)]
