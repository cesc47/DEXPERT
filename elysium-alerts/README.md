# Elysium market-cap alerts

Te manda una notificación push al móvil la primera vez que un token supera
**$20k de market cap** en:

| Launchpad | Qué vigila | Fuente |
|---|---|---|
| **Montra** | Sólo tokens pareados con **MONTRA** (`0x063f…f327`) | `https://api.montramarkets.xyz/api/tokens?quote=<MONTRA>&sort=mcap` |
| **Ascend** | Tokens del par **KNTQ** | `ASCEND_API_URL` (ver abajo) |

Se ejecuta en GitHub Actions cada 5 minutos. El workflow está en
`elysium-alerts/workflow.yml` y hay que copiarlo a `.github/workflows/` (paso 3).
Cada token se notifica una sola vez. En la primera ejecución sólo se registran
los que ya están por encima del umbral, sin avisar, para no recibir cientos de
notificaciones de golpe.

## Puesta en marcha (5 minutos)

1. **App ntfy en el móvil**: instala *ntfy* (Android / iOS), pulsa **+** y
   suscríbete a un topic secreto, p. ej. `elysium-28615aa06123b407`
   (quien conozca el nombre puede leerlo, así que no uses uno fácil).
2. **Secret en GitHub**: repo → Settings → Secrets and variables → Actions →
   *New repository secret* → `NTFY_TOPIC` = el topic del paso 1.
3. **Activar el workflow**: en GitHub, en la rama `main`, *Add file → Create new file*
   con el nombre `.github/workflows/elysium-alerts.yml` y pega el contenido de
   `elysium-alerts/workflow.yml`. `alerts.py` también tiene que estar en `main`
   (merge de esta rama). Los cron de GitHub sólo corren en la rama por defecto.
4. **Probar**: Actions → *Elysium market-cap alerts* → *Run workflow* →
   marca *test_notification*. Debe llegarte un aviso al móvil.

### Opcional
- **Telegram** además de ntfy: secrets `TELEGRAM_BOT_TOKEN` (de @BotFather) y
  `TELEGRAM_CHAT_ID`.
- **Cambiar umbral**: variable de repositorio `THRESHOLD_USD` (por defecto `20000`).

## Ascend: falta la URL de su API

`app.ascendlaunch.xyz` está detrás de Cloudflare y bloquea servidores, así que
no se pudo ver qué llamada hace la web. Su API (`https://api.ascendlaunch.xyz`)
sí responde. Para sacarla:

1. Abre `https://app.ascendlaunch.xyz/?pair=kntq&page=1` en Chrome de escritorio.
2. F12 → pestaña **Network** → filtro **Fetch/XHR** → recarga.
3. Busca la petición que devuelve la lista de tokens (con market caps) y copia su URL.
4. Guárdala como **variable** de repositorio `ASCEND_API_URL`.

El script detecta solo los campos de dirección y market cap habituales
(`marketCapUsd`, `mcap`, `market_cap`…). Si Ascend usa otros nombres, habrá que
ajustar `MCAP_KEYS` en `alerts.py`.

## Ejecutar en local

```bash
DRY_RUN=1 ALERT_EXISTING=1 python3 elysium-alerts/alerts.py   # imprime, no envía
NTFY_TOPIC=mi-topic python3 elysium-alerts/alerts.py
```
