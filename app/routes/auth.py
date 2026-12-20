from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from app.database import Database, User
from app.schemas import Account, Credentials, Error, Token
from app.services import auth as auth_service

router = APIRouter(tags=["Авторизация"])
bearer = HTTPBearer(bearerFormat="JWT", description="Вставьте access_token из POST /login.")


@router.post(
    "/register", status_code=201, summary="Создать аккаунт", responses={400: {"model": Error}}
)
def register(data: Credentials, db: Database) -> Account:
    account = auth_service.register(db, data)
    if account is None:
        raise HTTPException(400, "Имя пользователя занято")
    return account


@router.post("/login", summary="Получить JWT на один час", responses={401: {"model": Error}})
def login(data: Credentials, db: Database) -> Token:
    token = auth_service.login(db, data)
    if token is None:
        raise HTTPException(401, "Неверное имя или пароль", headers={"WWW-Authenticate": "Bearer"})
    return token


def get_current_user(
    credentials: Annotated[HTTPAuthorizationCredentials, Depends(bearer)], db: Database
) -> User:
    user = auth_service.authenticate(db, credentials.credentials)
    if user is None:
        raise HTTPException(401, "Недействительный токен", headers={"WWW-Authenticate": "Bearer"})
    return user


CurrentUser = Annotated[User, Depends(get_current_user)]
