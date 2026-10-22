use crate::protocol::Error;
use futures::lock::Mutex;
use mimir_plugin_sdk::raw::session_control as api;
use serde_json::Value;
use std::{
    cell::{Cell, RefCell},
    future::Future,
    rc::Rc,
};

pub struct ContentOwner {
    pub conversation: String,
    active: Cell<bool>,
}

impl ContentOwner {
    pub fn new(conversation: String) -> Self {
        Self {
            conversation,
            active: Cell::new(true),
        }
    }

    fn check(&self) -> Result<(), Error> {
        if self.active.get() {
            Ok(())
        } else {
            Err(Error {
                code: "closed",
                message: "Conversation has closed.".into(),
                overlap: None,
            })
        }
    }
}

struct CachedEntry {
    owner: Rc<ContentOwner>,
    cut: Value,
    id: String,
    encoded: Rc<str>,
}

/// One immutable public entry across all owners. In-flight loads share the gate.
#[derive(Default)]
pub struct PublicEntryCache {
    current: RefCell<Option<CachedEntry>>,
    loading: Mutex<()>,
}

impl PublicEntryCache {
    pub fn close(&self, owner: &Rc<ContentOwner>) {
        owner.active.set(false);
        let mut current = self.current.borrow_mut();
        if current
            .as_ref()
            .is_some_and(|entry| Rc::ptr_eq(&entry.owner, owner))
        {
            *current = None;
        }
    }

    pub async fn get(
        &self,
        owner: Rc<ContentOwner>,
        cut: &api::JournalCut,
        id: &str,
        validate_owner: impl Future<Output = Result<(), Error>>,
        load: impl Future<Output = Result<String, Error>>,
    ) -> Result<Rc<str>, Error> {
        let _loading = self.loading.lock().await;
        owner.check()?;
        validate_owner.await?;
        owner.check()?;
        let cut = serde_json::to_value(cut).expect("native cut serializes");
        if let Some(entry) = self.current.borrow().as_ref()
            && Rc::ptr_eq(&entry.owner, &owner)
            && entry.cut == cut
            && entry.id == id
        {
            return Ok(entry.encoded.clone());
        }
        self.current.borrow_mut().take();
        let encoded = load.await?;
        owner.check()?;
        let encoded: Rc<str> = Rc::from(encoded);
        *self.current.borrow_mut() = Some(CachedEntry {
            owner,
            cut,
            id: id.into(),
            encoded: encoded.clone(),
        });
        Ok(encoded)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use futures::{FutureExt, executor::block_on};
    use serde_json::json;

    fn cut(leaf: &str) -> api::JournalCut {
        api::JournalCut {
            journal: api::JournalRef::Root,
            leaf: Some(leaf.into()),
        }
    }

    #[test]
    fn repeated_chunks_validate_owner_without_reloading_one_large_entry() {
        block_on(async {
            let cache = PublicEntryCache::default();
            let owner = Rc::new(ContentOwner::new("conversation".into()));
            let data = serde_json::to_string(
                &json!([{"id":"entry:0","text":"🦀".repeat(9 * 1024 * 1024)}]),
            )
            .unwrap();
            let loads = Cell::new(0);
            let checks = Cell::new(0);
            let mut offset = 0;
            loop {
                let encoded = cache
                    .get(
                        owner.clone(),
                        &cut("leaf"),
                        "entry",
                        async {
                            checks.set(checks.get() + 1);
                            Ok(())
                        },
                        async {
                            loads.set(loads.get() + 1);
                            Ok(data.clone())
                        },
                    )
                    .await
                    .unwrap();
                let chunk = crate::transfer::content_chunk(
                    json!({"conversation_id":"conversation","cut":cut("leaf"),"entry_id":"entry"}),
                    &encoded,
                    offset,
                    65536,
                )
                .unwrap();
                assert_eq!(
                    chunk["data"].as_str().unwrap(),
                    &data[offset as usize..offset as usize + chunk["data"].as_str().unwrap().len()]
                );
                offset += chunk["data"].as_str().unwrap().len() as u64;
                assert!(
                    crate::protocol::encode(&json!({"id":9_007_199_254_740_991u64,"result":chunk}))
                        .unwrap()
                        .len()
                        - 4
                        <= 65536
                );
                if chunk["next_offset"].is_null() {
                    break;
                }
            }
            assert_eq!(offset as usize, data.len());
            assert!(offset > crate::protocol::MAX_FRAME as u64);
            assert_eq!(loads.get(), 1);
            assert!(checks.get() > 500);
        });
    }

    #[test]
    fn cache_keys_do_not_authorize_other_conversations_cuts_entries_or_attachments() {
        block_on(async {
            let cache = PublicEntryCache::default();
            let first = Rc::new(ContentOwner::new("first".into()));
            let second = Rc::new(ContentOwner::new("second".into()));
            let loaded = cache
                .get(
                    first.clone(),
                    &cut("leaf"),
                    "entry",
                    async { Ok(()) },
                    async { Ok("[1]".into()) },
                )
                .await
                .unwrap();
            for (owner, cut, id) in [
                (second.clone(), cut("leaf"), "entry"),
                (first.clone(), cut("foreign"), "entry"),
                (first.clone(), cut("leaf"), "foreign"),
            ] {
                assert_eq!(
                    cache
                        .get(owner, &cut, id, async { Ok(()) }, async {
                            Err(Error::not_found())
                        })
                        .await
                        .unwrap_err()
                        .code,
                    "not_found"
                );
            }
            assert_eq!(&*loaded, "[1]");
            cache
                .get(
                    first.clone(),
                    &cut("leaf"),
                    "entry",
                    async { Ok(()) },
                    async { Ok("[1]".into()) },
                )
                .await
                .unwrap();
            assert!(
                cache
                    .get(
                        first.clone(),
                        &cut("leaf"),
                        "entry",
                        async { Err(Error::not_found()) },
                        async { panic!("authority failure must not load") }
                    )
                    .await
                    .is_err()
            );
            cache.close(&second);
            assert_eq!(
                &*cache
                    .get(
                        first.clone(),
                        &cut("leaf"),
                        "entry",
                        async { Ok(()) },
                        async { panic!("closing another owner must not evict this one") }
                    )
                    .await
                    .unwrap(),
                "[1]"
            );
            cache.close(&first);
            assert!(cache.current.borrow().is_none());
            assert_eq!(
                cache
                    .get(first, &cut("leaf"), "entry", async { Ok(()) }, async {
                        panic!("closed owner cannot load")
                    })
                    .await
                    .unwrap_err()
                    .code,
                "closed"
            );
            let reopened = Rc::new(ContentOwner::new("first".into()));
            assert_eq!(
                &*cache
                    .get(reopened, &cut("leaf"), "entry", async { Ok(()) }, async {
                        Ok("[2]".into())
                    })
                    .await
                    .unwrap(),
                "[2]"
            );
        });
    }

    #[test]
    fn close_during_hydration_cannot_repopulate_the_cache() {
        block_on(async {
            let cache = PublicEntryCache::default();
            let owner = Rc::new(ContentOwner::new("conversation".into()));
            let (send, receive) = futures::channel::oneshot::channel::<String>();
            let cut = cut("leaf");
            let read = cache.get(owner.clone(), &cut, "entry", async { Ok(()) }, async {
                Ok(receive.await.unwrap())
            });
            futures::pin_mut!(read);
            assert!(read.as_mut().now_or_never().is_none());
            cache.close(&owner);
            send.send("[1]".into()).unwrap();
            assert_eq!(read.await.unwrap_err().code, "closed");
            assert!(cache.current.borrow().is_none());
        });
    }
}
