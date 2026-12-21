---
date: 2026-12-15
author: Wholesale team
---
# Stockist API

Shops that sell our mugs, teapots and lamp shades are our stockists. The
stockist API lets a stockist's own system check our stock and place
orders without writing to us. Every request goes to
`https://api.shop.example/v1` and every answer is JSON.

## Getting a key

Write to wholesale@shop.example with your stockist number. The wholesale
team sends you a key within two working days. A key is a long string
that starts with `sk_live_`. Keep it secret:

- Store it in an environment variable, never in your code.
- Use one key for each system that calls the API.
- If a key leaks, write to us at once and we turn it off.

Send the key with every request, in the `Authorization` header, after
the word `Bearer`.

## Checking stock

Ask for one product by its SKU, the stock code printed on its box and
in the wholesale price list. The answer says how many are ready to ship
today, and when the next batch is due if the workshop is making more.

```bash
# How many small Harbour mugs are ready to ship?
curl https://api.shop.example/v1/stock/HRB-MUG-S \
  -H "Authorization: Bearer $SHOP_API_KEY"
```

The answer:

```json
{
  "sku": "HRB-MUG-S",
  "in_stock": 140,
  "next_batch": "2027-01-20"
}
```

`in_stock` counts single items, not boxes. `next_batch` is `null` when
no batch is planned.

## Placing an order

### Create an order

Mugs and teapots are sold in boxes of six. An order needs at least four
boxes in all, and you can mix products. Give each order your own
reference, such as your purchase order number, so you can find it later.
This example in Python orders two boxes of small Harbour mugs and one
of large teapots:

```python
import os

import httpx

# Two boxes of small Harbour mugs, one of large teapots
order = {
    "items": [
        {"sku": "HRB-MUG-S", "boxes": 2},
        {"sku": "HRB-TEA-L", "boxes": 1},
    ],
    "reference": "PO-2291",
}

# The key comes from the environment, never from the code
response = httpx.post(
    "https://api.shop.example/v1/orders",
    json=order,
    headers={"Authorization": f"Bearer {os.environ['SHOP_API_KEY']}"},
)
print(response.json()["order_id"])
```

The answer holds the new order's `order_id`, such as `ord_8231`, and its
status, `received`. Keep the `order_id`: every other request about the
order needs it.

### Order status

Ask for an order with `GET /orders/{order_id}`. Its `status` is one of
these:

| Status | What it means |
| --- | --- |
| `received` | We have the order and are checking the stock |
| `packed` | The boxes are packed and wait for the carrier |
| `shipped` | The carrier has the boxes; `tracking` holds the number |
| `cancelled` | The order was cancelled and nothing was charged |

### Cancelling an order

Send `DELETE /orders/{order_id}` while the status is `received`. Once
an order is `packed`, it can no longer be cancelled: write to the
wholesale team instead, and they will take the boxes back when they
arrive.

## Errors

When a request fails, the answer has a `status` code and an `error`
that says why. The ones you are most likely to see:

| Code | Error | What to do |
| --- | --- | --- |
| 400 | `boxes_too_few` | Order at least four boxes in all |
| 401 | `bad_key` | Check the key and the `Bearer` before it |
| 404 | `unknown_sku` | Check the SKU against the price list |
| 409 | `already_packed` | Too late to cancel: write to us |
| 429 | `too_many_requests` | Wait as many seconds as `Retry-After` says |

Errors are never charged, and a failed order places nothing.

## Limits

Each key may send 60 requests a minute. Past that, the API answers 429
and the `Retry-After` header says how many seconds to wait. Stock
changes slowly, so there is no need to ask about the same product more
than once an hour.
